"""Il decode fuso (torch.compile) coincide con quello normale. In fp32 la differenza è solo rumore numerico.

Richiede una GPU: usa il riferimento torch della decode-attention, quindi non serve il kernel CUDA vero.
"""

import copy
import os
import sys
import tempfile

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_model as TM  # noqa: E402

from seppia.loader import load_converted  # noqa: E402
from seppia.model import InklingModel, decode_attention_ref  # noqa: E402
from seppia.moe_ref import ReferenceExperts  # noqa: E402


def clone_session(s):
    c = copy.copy(s)
    c.caches = [copy.copy(x) for x in s.caches]
    for x in c.caches:
        for n in ("k", "v", "kpos", "kconv", "vconv", "aconv", "mconv"):
            setattr(x, n, getattr(x, n).clone())
    return c


@pytest.mark.skipif(not torch.cuda.is_available(), reason="serve una GPU")
def test_fused_decode_matches_normal_decode():
    torch.manual_seed(5)
    with tempfile.TemporaryDirectory() as tmp:
        TM.build(tmp)
        cfg, dense, store = load_converted(os.path.join(tmp, "sp"))
        model = InklingModel(cfg, dense, ReferenceExperts(store, cfg, "cuda"), "cuda", dtype=torch.float32)
        model.decode_attn = decode_attention_ref
        ids = torch.randint(0, 290, (30,), device="cuda")
        start = model.new_session(max_len=64)
        with torch.no_grad():
            model.forward(start, model.embed(ids), torch.arange(30, device="cuda"), kv_len=30)
        model.enable_fused()
        fused = model.fused
        outputs = {}
        for name in ("normale", "fuso"):
            model.fused = None if name == "normale" else fused
            session, layers, logits = clone_session(start), [], []
            original = model.layer

            def traced(li, cache, h, blocks, msgs, qpos, moe, kv_len=None, _o=original, _l=layers):
                out = _o(li, cache, h, blocks, msgs, qpos, moe, kv_len)
                _l.append(out.float().cpu())
                return out

            model.layer = traced
            with torch.no_grad():
                for step, tok in enumerate((5, 77, 120, 9)):
                    h = model.forward(session, model.embed(torch.tensor([tok])),
                                      torch.tensor([30 + step], device="cuda"), kv_len=31 + step)
                    logits.append(model.lm_head(h).float().cpu())
            model.layer = original
            outputs[name] = (layers, torch.cat(logits))
        (la, ga), (lb, gb) = outputs["normale"], outputs["fuso"]
        worst = max(((a - b).norm() / a.norm()).item() for a, b in zip(la, lb))
        print(f"{len(la)} applicazioni di layer: errore relativo massimo {worst:.2e}; logit {(ga - gb).abs().max():.2e}")
        assert worst < 1e-4 and (ga - gb).abs().max() < 1e-3
