"""Prodotto con pesi int8 per riga (W8A16): kernel CUDA contro il riferimento in torch. Richiede una GPU."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from seppia.w8 import Q8, quantize_rows  # noqa: E402

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="serve una GPU")


def test_quantize_rows_is_accurate():
    torch.manual_seed(0)
    w = torch.randn(300, 256) * torch.rand(300, 1)  # righe con scale molto diverse
    q, s = quantize_rows(w, chunk=128)
    assert q.dtype == torch.int8 and q.abs().max() <= 127
    err = ((q.float() * s[:, None] - w).norm(dim=1) / w.norm(dim=1)).max().item()
    assert err < 0.01, err  # ~0,3% attesi per 8 bit


@needs_cuda
@pytest.mark.parametrize("n,k", [(1024, 2304), (3072, 2304), (2304, 3072), (24, 2304), (20000, 2304), (64, 16)])
def test_w8_gemv_matches_reference(n, k):
    from seppia.ext import cuda_ext

    ext = cuda_ext()
    torch.manual_seed(1)
    w = (torch.randn(n, k, device="cuda") * 0.05).bfloat16()
    x = torch.randn(1, k, device="cuda").bfloat16()
    q8 = Q8.from_weight(w)
    got = ext.w8_gemv(x, q8.q, q8.scale).float()
    ref = (q8.dequantize(torch.float32) @ x.float().t()).t()  # stesso peso int8, accumulo in fp32
    assert torch.allclose(got, ref, rtol=1e-2, atol=1e-2 * ref.abs().max().item()), (got - ref).abs().max()
    # e rispetto al peso bf16 originale l'errore è quello della quantizzazione
    orig = torch.nn.functional.linear(x, w).float()
    rel = ((got - orig).norm() / orig.norm()).item()
    assert rel < 0.02, rel


@needs_cuda
def test_q8_apply_decode_and_prefill_agree():
    torch.manual_seed(2)
    w = (torch.randn(512, 2304, device="cuda") * 0.05).bfloat16()
    q8 = Q8.from_weight(w)
    x = torch.randn(4, 2304, device="cuda").bfloat16()
    batch = q8.apply(x).float()                                        # GEMM sul peso decompresso
    rows = torch.cat([q8.apply(x[i : i + 1]).float() for i in range(4)])  # kernel di decode
    assert ((batch - rows).norm() / batch.norm()).item() < 0.01


@needs_cuda
def test_w8_works_inside_compile_and_cuda_graph():
    """L'operazione registrata deve essere traducibile da torch.compile e catturabile in un CUDA graph."""
    torch.manual_seed(3)
    q8 = Q8.from_weight((torch.randn(1024, 2304, device="cuda") * 0.05).bfloat16())
    x = torch.randn(1, 2304, device="cuda").bfloat16()

    def f(x):
        return torch.ops.seppia.w8_linear(x, q8.q, q8.scale).float().tanh()

    compiled = torch.compile(f, dynamic=False)
    eager = f(x)
    assert torch.allclose(compiled(x), eager, atol=1e-2)
    g = torch.cuda.CUDAGraph()
    static = x.clone()
    compiled(static)
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        out = compiled(static)
    static.copy_(torch.randn(1, 2304, device="cuda").bfloat16())
    g.replay()
    assert torch.allclose(out, f(static), atol=1e-2)
