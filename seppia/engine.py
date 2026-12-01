"""Motore di inferenza: caricamento, piano della memoria, prefill, decode (eager o CUDA graph), generazione."""

from __future__ import annotations

import json
import os
import time
import warnings
from dataclasses import dataclass

import numpy as np
import torch

from .ext import require_cuda_ext, try_cpu_ext
from .loader import load_converted
from .model import InklingModel
from .moe import HybridExperts, Placement, choose_experts, estimate_decode_ms
from .sampling import SamplingParams, sample

GB = 1e9
# Il profilo di routing salvato perde metà del suo peso ogni PROFILE_HALF_LIFE richieste agli esperti osservate
# (un token ne genera 48 layer x 8 = 384: circa 10 mila token). Il vecchio uso conta sempre meno, ma non sparisce.
PROFILE_HALF_LIFE = 4_000_000


def merge_counts(base: np.ndarray | None, session: np.ndarray) -> np.ndarray:
    """Conteggi di routing: profilo salvato (con decadimento) + osservato in questa sessione. float64."""
    session = session.astype(np.float64)
    if base is None:
        return session
    return base.astype(np.float64) * 0.5 ** (session.sum() / PROFILE_HALF_LIFE) + session


@dataclass
class EngineConfig:
    model_dir: str
    device: str = "cuda"
    max_ctx: int = 32768
    vram_reserve_gb: float = 1.5  # attivazioni, workspace cuBLAS, CUDA graph, frammentazione
    expert_vram_gb: float | None = None  # forza il budget esperti (default: tutta la VRAM libera - riserva)
    cpu_threads: int | None = None  # default: core fisici
    cuda_graphs: bool = True
    prefill_chunk: int = 2048
    stream_min_tokens: int = 4
    cpu_precise: bool = True
    pin_experts: bool = True
    profile_path: str | None = None  # default: <model_dir>/expert_profile.npz
    adaptive: bool = True  # ripianifica gli esperti in VRAM tra una richiesta e l'altra
    dense_int8: bool = True  # pesi densi int8 per riga (W8A16): meno byte letti e circa 1,2 GB di VRAM in più
    fuse: bool = True  # decode con regioni fuse da torch.compile (compilazione alla prima volta: qualche minuto)
    verbose: bool = True


def physical_cores() -> int:
    try:
        import psutil

        n = psutil.cpu_count(logical=False)
        if n:
            return n
    except ImportError:
        pass
    return max(1, (os.cpu_count() or 2) // 2)


class Engine:
    def __init__(self, ec: EngineConfig):
        self.ec = ec
        t0 = time.time()
        dev = torch.device(ec.device if (ec.device != "cuda" or torch.cuda.is_available()) else "cpu")
        if dev.type != ec.device:
            warnings.warn("CUDA non disponibile: uso la CPU (lentissimo, solo per prova)")
        self.device = dev
        cuda = dev.type == "cuda"
        self.cuda_ext = require_cuda_ext() if cuda else None
        self.cpu_ext = try_cpu_ext()
        self.dtype = torch.bfloat16 if cuda else torch.float32

        cfg, dense, store = load_converted(ec.model_dir)
        self.cfg, self.store = cfg, store
        self.model = InklingModel(cfg, dense, None, dev, dtype=self.dtype, embed_device="cpu")
        del dense
        if self.model.ignored and ec.verbose:
            print(f"[seppia] {len(self.model.ignored)} tensori non usati ignorati (es. {self.model.ignored[0]})")
        if self.cuda_ext is not None and self.dtype == torch.bfloat16:
            self.model.decode_attn = self.cuda_ext.decode_attention
        self.dense_saved = 0
        if ec.dense_int8 and cuda and self.cuda_ext is not None and self.dtype == torch.bfloat16:
            self.dense_saved = self.model.quantize_dense()
        self.fused = False
        if ec.fuse and cuda and self.cuda_ext is not None and self.dtype == torch.bfloat16:
            self._enable_fused()
        self.session = self.model.new_session(ec.max_ctx)

        self.pinned = bool(cuda and ec.pin_experts and store.pin())
        self.profile_path = ec.profile_path or os.path.join(ec.model_dir, "expert_profile.npz")
        self.base_counts = self._load_profile()

        if ec.expert_vram_gb is not None:
            budget = int(ec.expert_vram_gb * GB)
        elif cuda:
            torch.cuda.synchronize()
            free, _ = torch.cuda.mem_get_info()
            big = max(l.record_bytes for l in store.layouts)
            budget = int(free - ec.vram_reserve_gb * GB - 2 * big)
        else:
            budget = 0
        budget = max(0, budget)
        chosen, cap = choose_experts(cfg, store, budget, self.base_counts)
        placement = Placement(cfg, store, chosen, cap)
        threads = ec.cpu_threads or physical_cores()
        self.experts = HybridExperts(
            cfg, store, dev, placement, cuda_ext=self.cuda_ext, cpu_ext=self.cpu_ext, cpu_threads=threads,
            stream_min_tokens=ec.stream_min_tokens, cpu_precise=ec.cpu_precise,
        )
        self.model.experts = self.experts
        self.placement = placement
        self.capacity = cap
        self.graph = GraphDecoder(self) if (cuda and ec.cuda_graphs) else None
        self.tokens: list[int] = []  # token presenti nella cache
        self.pending: list[int] = []  # token generati ma non ancora passati al modello (es. lo stop)
        self.tokens_since_plan = 0
        self._tok = None
        self.load_time = time.time() - t0
        self.cpu_threads = threads
        if ec.verbose:
            print(self.report())

    # ------------------------------------------------------------------------------------------------------------
    def _enable_fused(self) -> None:
        """Compila il decode su una sessione minuscola; se non riesce si prosegue senza fusione."""
        from .fused import warm_up

        t0 = time.time()
        try:
            self.model.enable_fused()
            warm_up(self.model, self.device)
            self.fused = True
            if self.ec.verbose:
                print(f"[seppia] decode fuso pronto in {time.time() - t0:.0f}s")
        except Exception as ex:  # noqa: BLE001 - dipende da toolchain e versioni
            self.model.fused = None
            warnings.warn(f"fusione dei kernel non disponibile ({type(ex).__name__}: {str(ex)[:200]}); "
                          "uso il decode normale")

    @property
    def max_ctx(self) -> int:
        return self.session.max_len

    @property
    def tokenizer(self):
        if self._tok is None:
            from transformers import AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(self.ec.model_dir)
        return self._tok

    def stop_ids(self) -> set[int]:
        ids = set()
        eos = self.cfg.eos_token_id
        ids.update(eos if isinstance(eos, list) else [eos] if eos is not None else [])
        gc = os.path.join(self.ec.model_dir, "generation_config.json")
        if os.path.exists(gc):
            with open(gc) as f:
                e = json.load(f).get("eos_token_id")
            ids.update(e if isinstance(e, list) else [e] if e is not None else [])
        try:
            if self.tokenizer.eos_token_id is not None:
                ids.add(self.tokenizer.eos_token_id)
        except Exception:
            pass
        return ids

    def report(self) -> str:
        cfg, st, pl = self.cfg, self.store, self.placement
        lines = [f"Seppia — Inkling 2 Mini su {self.device} (caricato in {self.load_time:.1f}s)"]
        if self.device.type == "cuda":
            p = torch.cuda.get_device_properties(self.device)
            dense = sum(t.nbytes if hasattr(t, "scale") else t.numel() * t.element_size()
                        for n, t in self.model.w.items() if (t.q if hasattr(t, "scale") else t).device.type == "cuda")
            lines.append(f"  GPU: {p.name}, {p.total_memory / GB:.1f} GB")
            lines.append(f"  pesi densi in VRAM: {dense / GB:.2f} GB (embedding in RAM)"
                         + (f", int8 (-{self.dense_saved / GB:.2f} GB)" if self.dense_saved else ""))
            lines.append(f"  KV cache ({self.ec.max_ctx} token): {self.session.nbytes() / GB:.2f} GB")
            lines.append(f"  esperti in VRAM: {self.experts.vram_bytes() / GB:.2f} GB")
            lines.append(f"  memoria allocata: {torch.cuda.memory_allocated() / GB:.2f} GB")
        tot = st.num_layers * st.num_experts
        lines.append(f"  esperti in VRAM: {pl.num_gpu}/{tot}  (RAM {'pinned' if self.pinned else 'paginabile'}, "
                     f"{st.nbytes() / GB:.1f} GB)")
        per_layer = [(pl.slot_map[li] >= 0).sum() for li in range(st.num_layers)]
        lines.append("  per layer: " + " ".join(str(int(n)) for n in per_layer))
        est = estimate_decode_ms(cfg, st, pl)
        lines.append(f"  stima esperti/token: CPU {est['cpu_ms']:.1f} ms, GPU {est['gpu_ms']:.1f} ms "
                     f"(thread CPU: {self.cpu_threads}, kernel CPU {'esatto' if self.ec.cpu_precise else 'int8'})")
        if self.cpu_ext is not None:
            lines.append(f"  ISA CPU: {self.cpu_ext.isa()}")
        lines.append(f"  decode fuso (torch.compile): {'sì' if self.fused else 'no'}")
        lines.append(f"  CUDA graph: {'sì' if self.graph else 'no'}; profilo esperti: "
                     f"{'caricato' if self.base_counts is not None else 'assente (uniforme, priorità ai layer del loop)'}")
        return "\n".join(lines)

    # ------------------------------------------------------------------------------------------------------------
    # Profilo di routing e ripianificazione
    # ------------------------------------------------------------------------------------------------------------
    def _load_profile(self):
        if os.path.exists(self.profile_path):
            c = np.load(self.profile_path)["counts"]
            if c.shape == (self.store.num_layers, self.store.num_experts):
                return c.astype(np.float64)
        return None

    def routing_counts(self) -> np.ndarray:
        return merge_counts(self.base_counts, self.experts.counts.cpu().numpy())

    def save_profile(self, path: str | None = None):
        np.savez(path or self.profile_path, counts=self.routing_counts())

    def replan(self) -> int:
        """Riassegna gli slot VRAM in base al routing osservato. Ritorna i byte copiati."""
        chosen, _ = choose_experts(self.cfg, self.store, None, self.routing_counts(), capacity=self.capacity)
        pl = Placement(self.cfg, self.store, chosen, self.capacity, prev=self.placement.slot_map)
        moved = self.experts.apply_placement(pl)
        self.placement = pl
        self.tokens_since_plan = 0
        return moved

    def maybe_replan(self, min_tokens: int = 256):
        if self.ec.adaptive and self.device.type == "cuda" and self.tokens_since_plan >= min_tokens:
            moved = self.replan()
            if self.ec.verbose and moved:
                print(f"[seppia] esperti ripianificati: {moved / 1e6:.0f} MB copiati in VRAM")

    # ------------------------------------------------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------------------------------------------------
    def reset(self):
        self.session.reset()
        self.tokens, self.pending = [], []

    @torch.no_grad()
    def prefill(self, ids: list[int]) -> torch.Tensor:
        """Aggiunge `ids` alla cache; ritorna i logit dell'ultimo token."""
        m, s = self.model, self.session
        if s.pos + len(ids) > s.max_len:
            raise ValueError(f"contesto esaurito: {s.pos + len(ids)} > {s.max_len} (aumenta --ctx)")
        logits = None
        try:
            for i in range(0, len(ids), self.ec.prefill_chunk):
                chunk = ids[i : i + self.ec.prefill_chunk]
                T = len(chunk)
                x = m.embed(torch.tensor(chunk))
                qpos = torch.arange(s.pos, s.pos + T, device=self.device)
                h = m.forward(s, x, qpos, kv_len=s.pos + T)
                s.pos += T
                self.tokens.extend(chunk)
                logits = m.lm_head(h[-1:])[0]
        except BaseException:
            # il forward aggiorna cache e convoluzioni strada facendo: se si interrompe, lo stato non è più valido
            self.reset()
            raise
        self.tokens_since_plan += len(ids)
        return logits

    @torch.no_grad()
    def decode_eager(self, tok: int) -> torch.Tensor:
        m, s = self.model, self.session
        x = m.embed(torch.tensor([tok]))
        qpos = torch.tensor([s.pos], device=self.device)
        h = m.forward(s, x, qpos, kv_len=s.pos + 1)
        return m.lm_head(h)[0]

    @torch.no_grad()
    def decode(self, tok: int) -> torch.Tensor:
        s = self.session
        if s.pos + 1 > s.max_len:
            raise ValueError("contesto esaurito")
        try:
            if self.graph is not None and not self.graph.failed:
                logits = self.graph.step(tok)
            else:
                logits = self.decode_eager(tok)
        except BaseException:
            self.reset()  # come in prefill: un passo interrotto lascia la cache aggiornata a metà
            raise
        s.pos += 1
        self.tokens.append(tok)
        self.tokens_since_plan += 1
        return logits

    # ------------------------------------------------------------------------------------------------------------
    def _sync_prefix(self, prompt: list[int]) -> list[int]:
        """Riusa la cache se il prompt estende quanto già elaborato (chat a più turni). Ritorna i token da passare."""
        known = self.tokens + self.pending
        n = len(self.tokens)
        if len(prompt) > len(known) and prompt[: len(known)] == known and n > 0:
            self.pending = []
            return prompt[n:]
        self.maybe_replan()
        self.reset()
        return list(prompt)

    def generate(self, prompt: list[int], max_new_tokens: int = 512, sp: SamplingParams | None = None,
                 stop_ids: set[int] | None = None, on_token=None) -> tuple[list[int], dict]:
        sp = sp or SamplingParams()
        stop_ids = self.stop_ids() if stop_ids is None else stop_ids
        gen = torch.Generator(device=self.device)
        if sp.seed is not None:
            gen.manual_seed(sp.seed)
        else:
            gen.seed()
        todo = self._sync_prefix(prompt)
        budget = self.session.max_len - len(self.tokens) - len(todo)
        max_new_tokens = max(0, min(max_new_tokens, budget))
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits = self.prefill(todo)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        out: list[int] = []
        finish = "length"
        history = list(prompt)
        for _ in range(max_new_tokens):
            tok = sample(logits, sp, history, gen)
            if tok in stop_ids:
                self.pending = [tok]
                finish = "stop"
                break
            out.append(tok)
            history.append(tok)
            if on_token is not None and on_token(tok) is False:
                self.pending = []
                finish = "stop"
                break
            if len(out) == max_new_tokens:
                self.pending = []
                break
            logits = self.decode(tok)
        t2 = time.perf_counter()
        stats = {
            "prompt_tokens": len(prompt),
            "prefilled_tokens": len(todo),
            "completion_tokens": len(out),
            "prefill_s": t1 - t0,
            "decode_s": t2 - t1,
            "prefill_tok_s": len(todo) / max(t1 - t0, 1e-9),
            "decode_tok_s": max(len(out) - 1, 0) / max(t2 - t1, 1e-9),
            "finish_reason": finish,
        }
        return out, stats

    # ------------------------------------------------------------------------------------------------------------
    def chat_ids(self, messages: list[dict]) -> list[int]:
        ids = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        return list(ids)

    def close(self):
        if self.ec.adaptive and self.device.type == "cuda":
            try:
                self.save_profile()
            except OSError:
                pass


class GraphDecoder:
    """Decode con CUDA graph a segmenti.

    Il passo di decode attraversa 48 blocchi MoE. Ogni blocco divide il grafo in due:
      A_s: tutto fino al router del blocco s, poi copie D2H (indici, pesi, attivazione) in buffer pinned;
      B_s: esperti in VRAM (kernel GEMV fuso).
    Tra A_s e B_s l'host registra un evento; dopo aver lanciato B_s aspetta solo le copie di A_s e calcola sulla CPU
    gli esperti non residenti mentre la GPU esegue B_s; il risultato torna in VRAM prima di A_{s+1}, che lo somma.
    In totale ~97 lanci di grafo per token invece di migliaia di kernel lanciati da Python.
    """

    def __init__(self, engine: Engine):
        self.e = engine
        self.ready = False
        self.failed = False

    def step(self, tok: int) -> torch.Tensor:
        if not self.ready:
            logits = self.e.decode_eager(tok)  # primo token: eager (fa anche da warm-up)
            try:
                self.capture()
            except Exception as ex:  # pragma: no cover - dipende dal driver
                warnings.warn(f"cattura CUDA graph fallita ({ex}); continuo in modalità eager")
                self.failed = True
                torch.cuda.synchronize()
            return logits
        return self.replay(tok)

    def capture(self):
        e, m, cfg = self.e, self.e.model, self.e.cfg
        dev, H, k = e.device, cfg.hidden_size, cfg.num_experts_per_tok
        n = len(cfg.schedule())
        pin = dict(pin_memory=True)
        self.x_in = torch.zeros(1, H, dtype=e.dtype, device=dev)
        self.qpos_in = torch.zeros(1, dtype=torch.long, device=dev)
        self.qpos_host = torch.zeros(1, dtype=torch.long, **pin)
        self.h_idx = [torch.zeros(1, k, dtype=torch.int32, **pin) for _ in range(n)]
        self.h_wts = [torch.zeros(1, k, dtype=torch.float32, **pin) for _ in range(n)]
        self.h_x = [torch.zeros(1, H, dtype=torch.float32, **pin) for _ in range(n)]
        self.h_out = [torch.zeros(1, H, dtype=torch.float32, **pin) for _ in range(n)]
        self.cpu_dev = [torch.zeros(1, H, dtype=torch.float32, device=dev) for _ in range(n)]
        self.cpu_dirty = [False] * n
        self.calls: list[int] = []
        self.segments: list[tuple[str, torch.cuda.CUDAGraph, int | None]] = []
        # il pool dei grafi non può usare la memoria tenuta in cache da PyTorch (dopo un prefill lungo è quasi
        # tutta quella libera): va restituita al driver, come fa il gestore `torch.cuda.graph`
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        self.pool = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream(dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        torch.cuda.synchronize()
        self.active = None  # grafo con la cattura aperta
        with torch.cuda.stream(stream):
            try:
                self.cur = self._begin()
                h = m.forward(e.session, self.x_in, self.qpos_in, moe=self._capture_moe, kv_len=None)
                self.logits = m.lm_head(h)
                self._end()
                self.segments.append(("A", self.cur, None))
            except BaseException:
                self._abort()  # sullo stesso stream, altrimenti resta in cattura e anche l'eager fallisce
                raise
        torch.cuda.current_stream(dev).wait_stream(stream)
        torch.cuda.synchronize()
        self.events = [torch.cuda.Event() for _ in self.calls]
        self.ready = True

    def _begin(self):
        g = torch.cuda.CUDAGraph()
        g.capture_begin(pool=self.pool)
        self.active = g
        return g

    def _end(self):
        self.active.capture_end()
        self.active = None

    def _abort(self):
        """Chiude la cattura rimasta aperta e scarta i grafi parziali, senza coprire l'errore originale."""
        if self.active is not None:
            try:
                self.active.capture_end()
            except Exception as ex:
                warnings.warn(f"chiusura del CUDA graph interrotto fallita ({ex})")
            self.active = None
        self.cur = None
        self.segments = []

    def _capture_moe(self, li, x):
        e = self.e
        s = len(self.calls)
        self.calls.append(li)
        idx, wts = e.model.router(li, x)
        self.h_idx[s].copy_(idx, non_blocking=True)
        self.h_wts[s].copy_(wts.float(), non_blocking=True)
        self.h_x[s].copy_(x.float(), non_blocking=True)
        self._end()
        self.segments.append(("A", self.cur, s))
        g = self._begin()
        y = e.experts.gpu_decode(li, x, idx, wts)
        self._end()
        self.segments.append(("B", g, s))
        self.cur = self._begin()
        return e.experts.reduce(y, self.cpu_dev[s], x.dtype)

    def replay(self, tok: int) -> torch.Tensor:
        e, ex = self.e, self.e.experts
        self.x_in.copy_(e.model.embed(torch.tensor([tok])))
        self.qpos_host[0] = e.session.pos
        self.qpos_in.copy_(self.qpos_host, non_blocking=True)
        for kind, g, s in self.segments:
            g.replay()
            if s is None:
                continue
            if kind == "A":
                self.events[s].record()
                continue
            # B_s è in coda sulla GPU: intanto la CPU calcola i suoi esperti
            self.events[s].synchronize()
            li = self.calls[s]
            idx_h = self.h_idx[s]
            on_cpu = ex.on_cpu_mask(li, idx_h)
            if bool(on_cpu.any()):
                ex.cpu_compute(li, self.h_x[s], idx_h, self.h_wts[s], on_cpu, self.h_out[s])
                self.cpu_dev[s].copy_(self.h_out[s], non_blocking=True)
                self.cpu_dirty[s] = True
            elif self.cpu_dirty[s]:
                self.cpu_dev[s].zero_()
                self.cpu_dirty[s] = False
        return self.logits[0]
