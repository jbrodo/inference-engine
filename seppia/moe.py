"""Backend MoE ibrido GPU + CPU.

Gli esperti di un layer stanno in tre posti possibili:

* VRAM (pool statico di slot, `slot_map[layer, expert] >= 0`): calcolati dal kernel GEMV fuso (decode) o con
  dequant + GEMM sui tensor core (prefill);
* RAM: calcolati dai kernel AVX2 sulla CPU, in parallelo alla GPU;
* RAM ma "streamati" in VRAM durante il prefill, quando molti token del blocco usano lo stesso esperto e conviene
  una copia DMA (≈0,4 ms per 4,5 MB su PCIe 3.0 x16, ≈12 GB/s misurati) piuttosto che il calcolo su CPU.

Le statistiche di routing (`counts`) servono al planner per scegliere quali esperti tenere in VRAM.
"""

from __future__ import annotations

import concurrent.futures as cf

import numpy as np
import torch

from .formats import FORMAT_ID, dequant_record, expert_forward_reference, record_view, softcap

# costo relativo CPU per byte (MXFP8 è più lento da decodificare su CPU)
CPU_COST = {"nvfp4": 1.0, "mxfp8": 1.5}


class Placement:
    """Quali esperti stanno in VRAM. `slots[(layer, expert)] = indice nel pool del formato del layer`."""

    def __init__(self, cfg, store, chosen: list[tuple[int, int]], capacity: dict[str, int], prev=None):
        """`prev`: slot_map precedente; gli esperti che restano in VRAM mantengono lo slot (meno copie)."""
        self.capacity = capacity
        L, E = store.num_layers, store.num_experts
        self.slot_map = np.full((L, E), -1, dtype=np.int32)
        taken = {f: set() for f in capacity}
        rest = []
        for li, e in chosen:
            fmt = store.layouts[li].fmt
            s = -1 if prev is None else int(prev[li, e])
            if 0 <= s < capacity.get(fmt, 0) and s not in taken[fmt]:
                self.slot_map[li, e] = s
                taken[fmt].add(s)
            else:
                rest.append((li, e))
        free = {f: iter(sorted(set(range(capacity.get(f, 0))) - taken[f])) for f in capacity}
        for li, e in rest:
            s = next(free.get(store.layouts[li].fmt, iter(())), None)  # formato senza slot: resta sulla CPU
            if s is not None:
                self.slot_map[li, e] = s
        self.used = {
            f: int(sum((self.slot_map[li] >= 0).sum() for li in range(L) if store.layouts[li].fmt == f)) for f in capacity
        }

    @property
    def num_gpu(self) -> int:
        return int((self.slot_map >= 0).sum())


def layer_passes(cfg) -> np.ndarray:
    p = np.ones(cfg.num_hidden_layers)
    p[cfg.loop_layer_index_start : cfg.loop_layer_index_end] = cfg.loop_num_passes
    return p


def choose_experts(cfg, store, budget_bytes: int | None, counts: np.ndarray | None = None,
                   capacity: dict[str, int] | None = None) -> tuple[list, dict]:
    """Knapsack greedy: massimizza il tempo CPU risparmiato per byte di VRAM.

    beneficio(l, e) = passate(l) * frequenza(l, e) * costo_cpu(formato) ; peso = byte del record.
    Senza profilo la frequenza è uniforme: vincono i layer del loop (eseguiti 3 volte per token).
    Con `capacity` (slot per formato già allocati) il vincolo è sul numero di slot invece che sui byte.
    """
    L, E = store.num_layers, store.num_experts
    passes = layer_passes(cfg)
    if counts is None or counts.sum() == 0:
        freq = np.full((L, E), 1.0 / E)
    else:
        c = counts.astype(np.float64)
        freq = (c + 1.0) / (c.sum(1, keepdims=True) + E)  # smoothing
    items = []
    for li in range(L):
        lay = store.layouts[li]
        ratio = passes[li] * freq[li] * CPU_COST[lay.fmt]
        items += [(float(ratio[e]), li, e, lay.record_bytes) for e in range(E)]
    items.sort(key=lambda t: -t[0] / t[3])  # beneficio per byte di VRAM
    chosen, cap, used = [], {}, 0
    for _, li, e, nb in items:
        fmt = store.layouts[li].fmt
        if capacity is not None:
            if cap.get(fmt, 0) >= capacity.get(fmt, 0):
                continue
        elif used + nb > budget_bytes:
            continue
        chosen.append((li, e))
        used += nb
        cap[fmt] = cap.get(fmt, 0) + 1
    return chosen, (dict(capacity) if capacity is not None else cap)


class HybridExperts:
    def __init__(self, cfg, store, device, placement: Placement, cuda_ext=None, cpu_ext=None, cpu_threads=None,
                 stream_min_tokens: int = 4, cpu_pool=None, cpu_precise: bool = True):
        self.cfg, self.store = cfg, store
        self.device = torch.device(device)
        self.cuda_ext, self.cpu_ext = cuda_ext, cpu_ext
        self.topk = cfg.num_experts_per_tok
        self.stream_min = stream_min_tokens
        self.cpu_precise = cpu_precise
        self.H, self.I = cfg.hidden_size, cfg.moe_intermediate_size
        self.is_cuda = self.device.type == "cuda"
        L, E = store.num_layers, store.num_experts
        if cpu_ext is not None and cpu_threads:
            cpu_ext.set_threads(int(cpu_threads))
        self.pool_exec = cpu_pool or cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="seppia-cpu")

        # pool VRAM per formato
        self.layout_of = {lay.fmt: lay for lay in store.layouts}
        self.pools = {
            fmt: torch.empty(max(1, placement.capacity.get(fmt, 0)), lay.record_bytes, dtype=torch.uint8, device=self.device)
            for fmt, lay in self.layout_of.items()
        }
        self.factors = store.factors.to(self.device).contiguous()
        self.factors_cpu = store.factors.contiguous()
        self.slot_map_host = np.full((L, E), -1, dtype=np.int32)
        self.slot_map = torch.full((L, E), -1, dtype=torch.int32, device=self.device)
        self._deq_cache = {}
        self.apply_placement(placement)
        self.counts = torch.zeros(L, E, dtype=torch.int64, device=self.device)
        self.copy_stream = torch.cuda.Stream(self.device) if self.is_cuda else None
        self.staging = None
        if self.is_cuda:
            big = max(l.record_bytes for l in store.layouts)
            self.staging = [torch.empty(big, dtype=torch.uint8, device=self.device) for _ in range(2)]
            self.staging_free = [torch.cuda.Event() for _ in range(2)]

    # ------------------------------------------------------------------------------------------------------------
    def vram_bytes(self) -> int:
        return sum(p.numel() for p in self.pools.values())

    def apply_placement(self, placement: Placement) -> int:
        """Carica in VRAM gli esperti scelti (solo quelli cambiati). Ritorna i byte trasferiti."""
        new = placement.slot_map
        moved = 0
        for li in range(new.shape[0]):
            fmt = self.store.layouts[li].fmt
            for e in np.nonzero((new[li] >= 0) & (new[li] != self.slot_map_host[li]))[0]:
                s = int(new[li, e])
                self.pools[fmt][s].copy_(self.store.records[li][e], non_blocking=True)
                moved += self.store.layouts[li].record_bytes
        self.slot_map_host = new.copy()
        self.slot_map.copy_(torch.from_numpy(new))
        if self.is_cuda:
            torch.cuda.current_stream(self.device).synchronize()
        self._deq_cache.clear()
        return moved

    def layer_args(self, li):
        lay = self.store.layouts[li]
        s = lay.sections
        return lay, (s["gu_w"][0], s["gu_s"][0], s["dn_w"][0], s["dn_s"][0])

    # ------------------------------------------------------------------------------------------------------------
    # Parte GPU del decode (catturabile in CUDA graph)
    # ------------------------------------------------------------------------------------------------------------
    def gpu_decode(self, li, x, idx, wts):
        """y f32[T*k, H] con zeri per gli esperti non in VRAM."""
        self.counts[li].index_add_(0, idx.reshape(-1).long(), torch.ones_like(idx.reshape(-1), dtype=torch.int64))
        lay, offs = self.layer_args(li)
        if self.cuda_ext is not None and self.is_cuda:
            return self.cuda_ext.moe_gemv(
                self.pools[lay.fmt], self.slot_map[li], idx.contiguous(), x.to(torch.bfloat16).contiguous(),
                self.factors[li], wts.float().contiguous(), FORMAT_ID[lay.fmt], self.H, self.I, *offs,
                self.cfg.mlp_gate_softcap, self.cfg.mlp_up_softcap,
            )
        return self._gpu_torch(li, x, idx, wts)

    def _dequant_slot(self, li, e, slot):
        key = (li, e)
        if key not in self._deq_cache:
            lay = self.store.layouts[li]
            rec = self.pools[lay.fmt][slot]
            self._deq_cache[key] = dequant_record(lay, rec, self.factors_cpu[li, e].tolist())
        return self._deq_cache[key]

    def _gpu_torch(self, li, x, idx, wts):
        # fallback senza estensione CUDA (test su CPU): stessa semantica del kernel
        T, k = idx.shape
        y = torch.zeros(T * k, self.H, dtype=torch.float32, device=x.device)
        idx_h = idx.cpu().numpy()
        for t in range(T):
            for j in range(k):
                e = int(idx_h[t, j])
                slot = int(self.slot_map_host[li, e])
                if slot < 0:
                    continue
                gu, dn = self._dequant_slot(li, e, slot)
                y[t * k + j] = expert_forward_reference(x[t : t + 1], gu, dn, self.cfg.mlp_gate_softcap,
                                                        self.cfg.mlp_up_softcap)[0] * wts[t, j].float()
        return y

    def reduce(self, y, cpu_out=None, dtype=torch.bfloat16):
        if self.cuda_ext is not None and self.is_cuda and dtype == torch.bfloat16:
            return self.cuda_ext.moe_reduce(y, self.topk, cpu_out)
        out = y.view(-1, self.topk, self.H).sum(1)
        if cpu_out is not None:
            out = out + cpu_out
        return out.to(dtype)

    # ------------------------------------------------------------------------------------------------------------
    # Parte CPU
    # ------------------------------------------------------------------------------------------------------------
    def cpu_compute(self, li, x_h, idx_h, wts_h, on_cpu, out_h):
        """Tutti tensori CPU; out_h f32[T, H] viene sovrascritto."""
        lay = self.store.layouts[li]
        if self.cpu_ext is not None:
            self.cpu_ext.moe_forward(
                self.store.records[li], FORMAT_ID[lay.fmt], self.H, self.I, self.factors_cpu[li], x_h, idx_h, wts_h,
                on_cpu, self.cfg.mlp_gate_softcap, self.cfg.mlp_up_softcap, out_h, self.cpu_precise,
            )
            return out_h
        out_h.zero_()
        T, k = idx_h.shape
        for t in range(T):
            for j in range(k):
                if not on_cpu[t, j]:
                    continue
                e = int(idx_h[t, j])
                gu, dn = dequant_record(lay, self.store.records[li][e], self.factors_cpu[li, e].tolist())
                out_h[t] += wts_h[t, j] * expert_forward_reference(
                    x_h[t : t + 1], gu, dn, self.cfg.mlp_gate_softcap, self.cfg.mlp_up_softcap)[0]
        return out_h

    def on_cpu_mask(self, li, idx_h: torch.Tensor) -> torch.Tensor:
        return torch.from_numpy(self.slot_map_host[li][idx_h.numpy()] < 0)

    # ------------------------------------------------------------------------------------------------------------
    # Ingresso generico (eager): decode con sovrapposizione GPU/CPU oppure prefill
    # ------------------------------------------------------------------------------------------------------------
    def run(self, li, x, idx, wts):
        T = x.shape[0]
        if T * self.topk <= 64:
            return self._run_decode(li, x, idx, wts)
        return self._run_prefill(li, x, idx, wts)

    def _run_decode(self, li, x, idx, wts):
        # 1) copie D2H accodate PRIMA del kernel GPU, così l'host può partire mentre la GPU calcola
        x_h = x.float().to("cpu", non_blocking=self.is_cuda)
        idx_h = idx.to("cpu", non_blocking=self.is_cuda)
        wts_h = wts.float().to("cpu", non_blocking=self.is_cuda)
        if self.is_cuda:
            ev = torch.cuda.Event()
            ev.record()
        y = self.gpu_decode(li, x, idx, wts)
        if self.is_cuda:
            ev.synchronize()
        on_cpu = self.on_cpu_mask(li, idx_h)
        cpu_dev = None
        if bool(on_cpu.any()):
            out_h = torch.empty(x.shape[0], self.H, dtype=torch.float32, pin_memory=self.is_cuda)
            self.cpu_compute(li, x_h, idx_h, wts_h, on_cpu, out_h)
            cpu_dev = out_h.to(self.device, non_blocking=self.is_cuda)
        return self.reduce(y, cpu_dev, x.dtype)

    def _expert_gemm(self, x_tok, gu, dn):
        h = x_tok @ gu.t()
        g, u = h[:, 0::2].float(), h[:, 1::2].float()
        a = softcap(g, self.cfg.mlp_gate_softcap) * torch.sigmoid(g) * softcap(u, self.cfg.mlp_up_softcap)
        return (a.to(dn.dtype) @ dn.t()).float()

    def _dequant_dev(self, lay, rec, factors):
        if self.cuda_ext is not None and self.is_cuda:
            fid = FORMAT_ID[lay.fmt]
            v = lambda n: record_view(lay, rec, n)  # noqa: E731
            gu = self.cuda_ext.dequant(v("gu_w"), v("gu_s"), fid, 2 * self.I, self.H, float(factors[0]))
            dn = self.cuda_ext.dequant(v("dn_w"), v("dn_s"), fid, self.H, self.I, float(factors[1]))
            return gu, dn
        gu, dn = dequant_record(lay, rec, factors)
        dt = torch.bfloat16 if self.is_cuda else torch.float32
        return gu.to(dt), dn.to(dt)

    def _run_prefill(self, li, x, idx, wts):
        T, k = idx.shape
        lay = self.store.layouts[li]
        self.counts[li].index_add_(0, idx.reshape(-1).long(), torch.ones(T * k, dtype=torch.int64, device=x.device))
        idx_h = idx.cpu()
        wts_h = wts.float().cpu()
        flat = idx_h.reshape(-1).numpy()
        counts = np.bincount(flat, minlength=self.store.num_experts)
        slots = self.slot_map_host[li]
        stream_set = np.nonzero((slots < 0) & (counts >= self.stream_min))[0] if self.is_cuda else np.array([], int)
        on_cpu = torch.from_numpy((slots[idx_h.numpy()] < 0) & ~np.isin(idx_h.numpy(), stream_set))

        fut = None
        if bool(on_cpu.any()):
            x_h = x.float().cpu()
            out_h = torch.empty(T, self.H, dtype=torch.float32, pin_memory=self.is_cuda)
            fut = self.pool_exec.submit(self.cpu_compute, li, x_h, idx_h, wts_h, on_cpu, out_h)

        out = torch.zeros(T, self.H, dtype=torch.float32, device=x.device)
        order = np.argsort(flat, kind="stable")
        bounds = np.concatenate([[0], np.cumsum(counts)])
        order_dev = torch.from_numpy(order).to(x.device)
        tok_dev = order_dev // k
        w_flat = wts.float().reshape(-1)
        xin = x.to(torch.bfloat16 if self.is_cuda else torch.float32)

        def contrib(e, gu, dn):
            sel = slice(int(bounds[e]), int(bounds[e + 1]))
            tok = tok_dev[sel]
            yv = self._expert_gemm(xin[tok], gu, dn) * w_flat[order_dev[sel]][:, None]
            out.index_add_(0, tok, yv)

        for e in np.nonzero((counts > 0) & (slots >= 0))[0]:
            rec = self.pools[lay.fmt][int(slots[e])]
            contrib(int(e), *self._dequant_dev(lay, rec, self.factors_cpu[li, e].tolist()))

        if len(stream_set):
            main = torch.cuda.current_stream(self.device)
            for n, e in enumerate(stream_set):
                b = n % 2
                buf = self.staging[b][: lay.record_bytes]
                with torch.cuda.stream(self.copy_stream):
                    self.copy_stream.wait_event(self.staging_free[b])
                    buf.copy_(self.store.records[li][int(e)], non_blocking=True)
                    ready = torch.cuda.Event()
                    ready.record(self.copy_stream)
                main.wait_event(ready)
                contrib(int(e), *self._dequant_dev(lay, buf, self.factors_cpu[li, e].tolist()))
                self.staging_free[b].record(main)

        if fut is not None:
            out += fut.result().to(x.device, non_blocking=self.is_cuda)
        return out.to(x.dtype)


def cpu_only_placement(cfg, store) -> Placement:
    return Placement(cfg, store, [], {fmt: 0 for fmt in {l.fmt for l in store.layouts}})


def estimate_decode_ms(cfg, store, placement: Placement, cpu_gbs: float = 25.0, gpu_gbs: float = 750.0) -> dict:
    """Stima grezza del tempo per token speso negli esperti (per il report del planner)."""
    passes = layer_passes(cfg)
    k = cfg.num_experts_per_tok
    cpu_b = gpu_b = 0.0
    for li, lay in enumerate(store.layouts):
        frac_gpu = (placement.slot_map[li] >= 0).mean()
        b = passes[li] * k * lay.record_bytes
        gpu_b += b * frac_gpu
        cpu_b += b * (1 - frac_gpu) * CPU_COST[lay.fmt]
    return {"cpu_ms": cpu_b / cpu_gbs / 1e6, "gpu_ms": gpu_b / gpu_gbs / 1e6}

