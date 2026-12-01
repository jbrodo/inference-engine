"""Selftest sulla GPU, benchmark e profilazione del routing."""

from __future__ import annotations

import time

import numpy as np
import torch

from .formats import (
    FORMAT_ID, MXFP8, NVFP4, ExpertLayout, dequant_record, expert_forward_reference, pack_record, quantize_mxfp8,
    quantize_nvfp4, record_view,
)
from .model import EMPTY, SINK, decode_attention_ref

# testi di calibrazione: italiano, inglese, codice, ragionamento
CALIBRATION = [
    "Spiegami in modo semplice come funziona la fotosintesi e perché è importante per la vita sulla Terra.",
    "Scrivi una email formale al mio condominio per segnalare un'infiltrazione d'acqua nel garage.",
    "Riassumi le cause principali della caduta dell'Impero romano d'Occidente in cinque punti.",
    "Write a Python function that parses a CSV file and returns the average of each numeric column.",
    "Explain the difference between TCP and UDP, with examples of when to use each.",
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n",
    "Un treno parte da Milano alle 8:15 e viaggia a 120 km/h. Un altro parte da Roma alle 9:00 a 150 km/h. "
    "La distanza è 570 km. A che ora si incrociano? Ragiona passo per passo.",
    "Traduci in inglese: 'Domani mattina andremo al mercato a comprare frutta e verdura fresca.'",
    "SELECT customer_id, SUM(total) FROM orders WHERE created_at >= '2026-01-01' GROUP BY customer_id",
    "What are the main trade-offs between mixture-of-experts and dense transformer models?",
]


def _make_records(fmt, H, I, E, seed=0):
    g = torch.Generator().manual_seed(seed)
    lay = ExpertLayout(fmt, H, I)
    recs, facs = [], []
    for _ in range(E):
        gu, dn = torch.randn(2 * I, H, generator=g) * 0.03, torch.randn(H, I, generator=g) * 0.03
        if fmt == NVFP4:
            a, b, f0 = quantize_nvfp4(gu)
            c, d, f1 = quantize_nvfp4(dn)
        else:
            (a, b), (c, d), f0, f1 = quantize_mxfp8(gu), quantize_mxfp8(dn), 1.0, 1.0
        recs.append(pack_record(lay, {"gu_w": a, "gu_s": b, "dn_w": c, "dn_s": d}))
        facs.append([f0, f1])
    return lay, torch.stack(recs), torch.tensor(facs, dtype=torch.float32)


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-12)).item()


def common_prefix(a, b) -> int:
    """Numero di token iniziali identici."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def selftest(model_dir: str | None = None, verbose: bool = True) -> bool:
    from .ext import cpu_ext, cuda_ext

    ok = True

    def check(name, good, detail):
        nonlocal ok
        ok &= bool(good)
        if verbose:
            print(f"  [{'OK' if good else 'ERRORE'}] {name}: {detail}")

    def report(name, err, tol):
        check(name, err < tol, f"errore relativo {err:.2e} (soglia {tol:.0e})")

    print("Kernel CPU:", cpu_ext().isa())
    H, I, E, k, T = 2304, 1152, 8, 8, 3
    for fmt in (NVFP4, MXFP8):
        lay, recs, facs = _make_records(fmt, H, I, E)
        x = torch.randn(T, H)
        ids = torch.stack([torch.randperm(E)[:k] for _ in range(T)]).int()
        wts = torch.rand(T, k)
        ref = torch.zeros(T, H)
        for t in range(T):
            for j in range(k):
                gu, dn = dequant_record(lay, recs[ids[t, j]], facs[ids[t, j]].tolist())
                ref[t] += wts[t, j] * expert_forward_reference(x[t : t + 1], gu, dn, 4.0, 25.0)[0]
        out = torch.empty(T, H)
        cpu_ext().moe_forward(recs, FORMAT_ID[fmt], H, I, facs, x, ids, wts, torch.ones(T, k, dtype=torch.bool),
                              4.0, 25.0, out, True)
        report(f"CPU MoE {fmt}", _rel(out, ref), 1e-4)
        if not torch.cuda.is_available():
            continue
        ext = cuda_ext()
        dev = "cuda"
        pool = recs.to(dev)
        slot_map = torch.arange(E, dtype=torch.int32, device=dev)
        xb = x.to(torch.bfloat16)
        s = lay.sections
        y = ext.moe_gemv(pool, slot_map, ids.to(dev), xb.to(dev), facs.to(dev), wts.to(dev), FORMAT_ID[fmt], H, I,
                         s["gu_w"][0], s["gu_s"][0], s["dn_w"][0], s["dn_s"][0], 4.0, 25.0)
        got = ext.moe_reduce(y, k, None).float().cpu()
        ref_b = torch.zeros(T, H)
        for t in range(T):
            for j in range(k):
                gu, dn = dequant_record(lay, recs[ids[t, j]], facs[ids[t, j]].tolist())
                ref_b[t] += wts[t, j] * expert_forward_reference(xb[t : t + 1].float(), gu, dn, 4.0, 25.0)[0]
        report(f"GPU MoE GEMV {fmt}", _rel(got, ref_b), 1e-2)
        # metà esperti assenti dalla VRAM -> devono contribuire zero
        slot_map2 = torch.where(torch.arange(E, device=dev) % 2 == 0, slot_map, -1)
        y2 = ext.moe_gemv(pool, slot_map2, ids.to(dev), xb.to(dev), facs.to(dev), wts.to(dev), FORMAT_ID[fmt], H,
                          I, s["gu_w"][0], s["gu_s"][0], s["dn_w"][0], s["dn_s"][0], 4.0, 25.0).cpu()
        absent = (ids.reshape(-1) % 2 == 1)
        report(f"GPU MoE slot assenti {fmt}", y2[absent].abs().max().item(), 1e-30)
        # dequant per il prefill
        gu_ref, dn_ref = dequant_record(lay, recs[1], facs[1].tolist())
        v = lambda n: record_view(lay, pool[1], n)  # noqa: E731
        gu = ext.dequant(v("gu_w"), v("gu_s"), FORMAT_ID[fmt], 2 * I, H, float(facs[1, 0])).cpu()
        dn = ext.dequant(v("dn_w"), v("dn_s"), FORMAT_ID[fmt], H, I, float(facs[1, 1])).cpu()
        report(f"GPU dequant {fmt}", max(_rel(gu, gu_ref), _rel(dn, dn_ref)), 1e-2)

    if torch.cuda.is_available():
        from .w8 import Q8

        torch.manual_seed(0)
        for n, k in ((1024, 2304), (2304, 3072), (20000, 2304)):
            w = (torch.randn(n, k, device="cuda") * 0.05).bfloat16()
            x = torch.randn(1, k, device="cuda").bfloat16()
            q8 = Q8.from_weight(w)
            got = cuda_ext().w8_gemv(x, q8.q, q8.scale).float()
            report(f"GPU GEMV int8 {n}x{k}", _rel(got, (q8.dequantize(torch.float32) @ x.float().t()).t()), 1e-2)
            report(f"GPU GEMV int8 {n}x{k} contro bf16", _rel(got, torch.nn.functional.linear(x, w).float()), 2e-2)
    if torch.cuda.is_available():
        ext = cuda_ext()
        torch.manual_seed(0)
        nh, nkv, hd, R = 24, 8, 128, 1024
        for name, S, window, pos in (("full", 4104, 0, 3000), ("sliding", 1032, 1024, 2900)):
            q = (torch.randn(nh, hd) * 0.3).bfloat16()
            K = (torch.randn(nkv, S, hd) * 0.3).bfloat16()
            V = torch.randn(nkv, S, hd).bfloat16()
            kpos = torch.full((S,), EMPTY, dtype=torch.long)
            kpos[0] = SINK
            if window:
                for p in range(pos - window + 1, pos + 1):
                    kpos[1 + p % window] = p
            else:
                kpos[1 : pos + 2] = torch.arange(pos + 1)
            qpos = torch.tensor([pos])
            rel = torch.randn(nh, R)
            sinks = torch.randn(nh)
            ref = decode_attention_ref(q, K, V, kpos, qpos, rel, sinks, window, hd**-0.5)
            got = ext.decode_attention(q.cuda(), K.cuda(), V.cuda(), kpos.cuda(), qpos.cuda(), rel.cuda(),
                                       sinks.cuda(), window, hd**-0.5).cpu()
            report(f"GPU decode-attention {name}", _rel(got, ref), 1e-2)

    if model_dir and torch.cuda.is_available():
        from .engine import Engine, EngineConfig
        from .sampling import SamplingParams

        print("Confronto CUDA graph / eager sul modello vero...")
        eng = Engine(EngineConfig(model_dir, max_ctx=8192, verbose=False, adaptive=False))
        prompt = eng.chat_ids([{"role": "user", "content": "Elenca tre fiumi italiani."}])
        greedy = SamplingParams(temperature=0)
        out_g, st = eng.generate(prompt, 24, greedy, stop_ids=set())
        # senza questo controllo, una cattura fallita farebbe confrontare l'eager con se stesso
        if not eng.fused and verbose:
            print("  [AVVISO] decode fuso (torch.compile) non attivo: il decode sarà più lento. Prova --no-fuse per "
                  "nasconderlo oppure controlla che torch.compile funzioni (serve un compilatore C++)")
        graph_used = eng.graph is not None and eng.graph.ready and not eng.graph.failed
        check("cattura CUDA graph", graph_used, "grafi attivi" if graph_used else "cattura fallita, decode in eager")

        # picco di memoria: più blocchi di prefill pieni con i CUDA graph già catturati. Con un solo blocco una
        # riserva di VRAM troppo piccola può passare inosservata
        long_len = 3 * eng.ec.prefill_chunk + 52
        long_prompt = np.random.default_rng(0).integers(1000, min(eng.cfg.unpadded_vocab_size, 100000),
                                                        long_len).tolist()
        try:
            eng.generate(long_prompt, 4, greedy, stop_ids=set())
            check(f"prefill di {long_len} token", True, "memoria sufficiente")
        except torch.cuda.OutOfMemoryError:
            check(f"prefill di {long_len} token", False,
                  "memoria GPU esaurita (prova un --prefill-chunk più piccolo o una --vram-reserve più alta)")
        torch.cuda.empty_cache()

        eng.graph = None
        eng.reset()
        out_e, _ = eng.generate(prompt, 24, greedy, stop_ids=set())
        if graph_used:
            # bf16 + ordine diverso delle somme: rare divergenze tardive sono possibili, le prime devono coincidere.
            # I primi 2 token non passano dai grafi (prefill e warm-up eager).
            n, need = common_prefix(out_g, out_e), 12
            check("CUDA graph vs eager", n >= need,
                  f"primi {n} token su {len(out_e)} identici (minimo {need})")
        print("  testo:", eng.tokenizer.decode(out_g))
        print(f"  decode: {st['decode_tok_s']:.1f} token/s")
    if ok and not torch.cuda.is_available():
        print("SELFTEST INCOMPLETO: CUDA non disponibile, i controlli sulla GPU non sono stati eseguiti")
        return False
    print("SELFTEST", "SUPERATO" if ok else "FALLITO")
    return ok


def bench(engine, prompt_len=512, gen_len=128, runs=2):
    from .sampling import SamplingParams

    greedy = SamplingParams(temperature=0)
    rng = np.random.default_rng(0)
    vocab = engine.cfg.unpadded_vocab_size
    for r in range(runs):
        prompt = rng.integers(1000, min(vocab, 100000), prompt_len).tolist()
        engine.reset()
        out, st = engine.generate(prompt, gen_len, greedy, stop_ids=set())
        print(f"run {r + 1}: prefill {st['prefill_tok_s']:.0f} token/s ({prompt_len} token), "
              f"decode {st['decode_tok_s']:.1f} token/s ({len(out)} token)")
    # banda effettiva del kernel CPU su un layer vero
    ex = engine.experts
    li = 0
    lay = engine.store.layouts[li]
    k = engine.cfg.num_experts_per_tok
    x = torch.randn(1, engine.cfg.hidden_size)
    ids = torch.arange(k, dtype=torch.int32)[None]
    on = torch.ones(1, k, dtype=torch.bool)
    out = torch.empty(1, engine.cfg.hidden_size)
    ex.cpu_compute(li, x, ids, torch.ones(1, k), on, out)
    t0 = time.perf_counter()
    for _ in range(10):
        ex.cpu_compute(li, x, ids, torch.ones(1, k), on, out)
    dt = (time.perf_counter() - t0) / 10
    print(f"CPU: {k} esperti {lay.fmt} in {dt * 1e3:.2f} ms -> {k * lay.record_bytes / dt / 1e9:.1f} GB/s "
          f"({engine.cpu_threads} thread)")


def profile(engine, texts: list[str] | None = None, save: bool = True):
    """Calcola il profilo di routing sui testi dati (default: corpus interno) e SOSTITUISCE quello precedente."""
    texts = texts or CALIBRATION
    engine.experts.counts.zero_()
    engine.base_counts = None
    t0 = time.time()
    n = 0
    for t in texts:
        ids = engine.chat_ids([{"role": "user", "content": t}])
        engine.reset()
        _, st = engine.generate(ids, 64)  # si ferma alla fine della risposta: oltre non c'è un uso reale
        n += st["prompt_tokens"] + st["completion_tokens"]
    counts = engine.routing_counts()
    engine.base_counts = counts
    engine.experts.counts.zero_()
    if save:
        np.savez(engine.profile_path, counts=counts)
    moved = engine.replan()
    print(f"profilo: {n} token in {time.time() - t0:.0f}s, salvato in {engine.profile_path} (sostituisce il "
          f"precedente); {moved / 1e6:.0f} MB di esperti riallocati")
    c = counts
    top = np.sort(c, axis=1)[:, ::-1]
    cov = top[:, : max(1, c.shape[1] // 4)].sum(1) / np.maximum(c.sum(1), 1)
    print("quota di routing coperta dal 25% di esperti più usati, per layer:",
          " ".join(f"{v:.0%}" for v in cov))
