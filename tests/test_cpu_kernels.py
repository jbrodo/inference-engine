"""Kernel CPU (C++/AVX2) contro il riferimento torch."""

import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from seppia.ext import cpu_ext  # noqa: E402
from seppia.formats import (  # noqa: E402
    MXFP8, NVFP4, ExpertLayout, dequant_record, expert_forward_reference, pack_record, quantize_mxfp8, quantize_nvfp4,
)


def make_layer(fmt, H, I, E, seed=0):
    g = torch.Generator().manual_seed(seed)
    lay = ExpertLayout(fmt, H, I)
    recs, facs = [], []
    for _ in range(E):
        gu = torch.randn(2 * I, H, generator=g) * 0.05
        dn = torch.randn(H, I, generator=g) * 0.05
        if fmt == NVFP4:
            a, b, f0 = quantize_nvfp4(gu); c, d, f1 = quantize_nvfp4(dn)
        else:
            (a, b), (c, d), f0, f1 = quantize_mxfp8(gu), quantize_mxfp8(dn), 1.0, 1.0
        recs.append(pack_record(lay, {"gu_w": a, "gu_s": b, "dn_w": c, "dn_s": d})); facs.append([f0, f1])
    return lay, torch.stack(recs), torch.tensor(facs, dtype=torch.float32)


def reference(lay, recs, facs, x, ids, wts, mask, gc=4.0, uc=25.0):
    out = torch.zeros_like(x)
    for t in range(x.shape[0]):
        for k in range(ids.shape[1]):
            if not mask[t, k]:
                continue
            e = int(ids[t, k])
            gu, dn = dequant_record(lay, recs[e], facs[e].tolist())
            out[t] += wts[t, k] * expert_forward_reference(x[t : t + 1], gu, dn, gc, uc)[0]
    return out


def check(fmt, H=256, I=128, E=6, T=5, k=3, precise=True):
    ext = cpu_ext()
    lay, recs, facs = make_layer(fmt, H, I, E)
    x = torch.randn(T, H)
    ids = torch.stack([torch.randperm(E)[:k] for _ in range(T)]).int()
    wts = torch.rand(T, k)
    mask = torch.rand(T, k) > 0.3
    out = torch.empty(T, H)
    ext.moe_forward(recs, 0 if fmt == NVFP4 else 1, H, I, facs, x, ids, wts, mask, 4.0, 25.0, out, precise)
    ref = reference(lay, recs, facs, x, ids, wts, mask)
    rel = ((out - ref).norm() / ref.norm()).item()
    print(f"{fmt} precise={precise}: errore relativo {rel:.2e}")
    # il percorso int8 quantizza le attivazioni per gruppi di 16: ~1e-2 è il rumore atteso
    assert rel < (2e-2 if not precise and fmt == NVFP4 else 1e-5), rel


def bench(fmt, H=2304, I=1152, E=8, k=8, iters=5, precise=True):
    ext = cpu_ext()
    lay, recs, facs = make_layer(fmt, H, I, E)
    x = torch.randn(1, H); ids = torch.arange(k).int()[None] % E; wts = torch.ones(1, k); mask = torch.ones(1, k, dtype=torch.bool)
    out = torch.empty(1, H)
    ext.moe_forward(recs, 0 if fmt == NVFP4 else 1, H, I, facs, x, ids, wts, mask, 4.0, 25.0, out, precise)
    t0 = time.perf_counter()
    for _ in range(iters):
        ext.moe_forward(recs, 0 if fmt == NVFP4 else 1, H, I, facs, x, ids, wts, mask, 4.0, 25.0, out, precise)
    dt = (time.perf_counter() - t0) / iters
    gb = k * lay.record_bytes / 1e9
    print(f"{fmt} precise={precise}: 8 esperti dimensione reale in {dt * 1e3:.2f} ms -> {gb / dt:.1f} GB/s effettivi")


def test_thread_count_applies_to_every_thread():
    """`omp_set_num_threads` vale solo per il thread che lo chiama: il prefill gira su un altro thread."""
    import concurrent.futures as cf

    ext = cpu_ext()
    ext.set_threads(3)
    with cf.ThreadPoolExecutor(1) as pool:
        assert ext.active_threads() == 3 and pool.submit(ext.active_threads).result() == 3


def test_kernels():
    check(NVFP4)
    check(NVFP4, precise=False)
    check(MXFP8)


if __name__ == "__main__":
    print("ISA:", cpu_ext(verbose=False).isa())
    check(NVFP4)
    check(NVFP4, precise=False)
    check(MXFP8)
    bench(NVFP4)
    bench(NVFP4, precise=False)
    bench(MXFP8)
