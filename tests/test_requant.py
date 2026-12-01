"""Ricompressione MXFP8 -> NVFP4 di un modello convertito, e quantizzatore NVFP4 (solo CPU)."""

import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_model as TM  # noqa: E402

from seppia.formats import E2M1_VALUES, MXFP8, NVFP4, dequant_nvfp4, quantize_nvfp4  # noqa: E402
from seppia.loader import load_converted  # noqa: E402
from seppia.model import InklingModel  # noqa: E402
from seppia.moe_ref import ReferenceExperts  # noqa: E402
from seppia.requant import requant  # noqa: E402


def quantize_nvfp4_reference(x):
    """Il quantizzatore originale: confronto con tutti gli 8 livelli."""
    x = x.float()
    R, C = x.shape
    factor = float(x.abs().max().clamp(min=1e-12) / (6.0 * 448.0))
    xs = (x / factor).view(R, C // 16, 16)
    scale = (xs.abs().amax(-1) / 6.0).clamp(min=2.0**-9).to(torch.float8_e4m3fn)
    q = xs / scale.float()[..., None]
    lut = torch.tensor(E2M1_VALUES[:8])
    code = (q.abs()[..., None] - lut.view(1, 1, 1, 8)).abs().argmin(-1) + 8 * (q < 0).long()
    code = code.view(R, C)
    return (code[:, 0::2] | (code[:, 1::2] << 4)).to(torch.uint8), scale.view(torch.uint8).view(R, C // 16), factor


def test_quantize_nvfp4_matches_reference():
    torch.manual_seed(0)
    x = torch.randn(256, 512) * torch.rand(256, 1) * 3
    new, ref = quantize_nvfp4(x), quantize_nvfp4_reference(x)
    assert torch.equal(new[1], ref[1]) and new[2] == ref[2]
    assert (new[0] != ref[0]).float().mean() < 1e-4  # al più qualche pareggio esatto
    deq = dequant_nvfp4(*new)
    assert ((deq - x).norm() / x.norm()).item() < 0.15  # 4 bit


def test_requant_model():
    torch.manual_seed(6)
    with tempfile.TemporaryDirectory() as tmp:
        TM.build(tmp)
        src, dst = os.path.join(tmp, "sp"), os.path.join(tmp, "sp4")
        errors = requant(src, dst, verbose=False)
        cfg, dense, store = load_converted(src)
        cfg4, dense4, store4 = load_converted(dst)
        mx = [li for li, lay in enumerate(store.layouts) if lay.fmt == MXFP8]
        assert mx and sorted(errors) == mx
        assert all(lay.fmt == NVFP4 for lay in store4.layouts)
        assert store4.nbytes() < store.nbytes()
        assert all(0 < e < 0.2 for e in errors.values()), errors  # 4 bit sui pesi
        # i layer NVFP4 restano identici, byte per byte
        for li in range(store.num_layers):
            if li not in mx:
                assert torch.equal(store.records[li], store4.records[li]) and torch.equal(store.factors[li], store4.factors[li])
        # il modello ricompresso gira e dà logit vicini a quelli originali
        ids = torch.randint(0, 290, (24,))
        outs = []
        for c, d, s in ((cfg, dense, store), (cfg4, dense4, store4)):
            m = InklingModel(c, d, ReferenceExperts(s, c), "cpu", dtype=torch.float32)
            sess = m.new_session(32)
            with torch.no_grad():
                outs.append(m.lm_head(m.forward(sess, m.embed(ids), torch.arange(24), kv_len=24)))
        rel = ((outs[0] - outs[1]).norm() / outs[0].norm()).item()
        assert torch.isfinite(outs[1]).all() and rel < 0.35, rel
        print(f"errore relativo dei logit dopo la ricompressione: {rel:.3f}")
