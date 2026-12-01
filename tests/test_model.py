"""Equivalenza del forward Seppia con transformers (Inkling2LoopForConditionalGeneration) su un modello tiny."""

import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(__file__))
import tiny  # noqa: E402

from seppia.convert import convert  # noqa: E402
from seppia.loader import load_converted  # noqa: E402
from seppia.model import InklingModel  # noqa: E402
from seppia.moe_ref import ReferenceExperts  # noqa: E402


def build(tmp):
    hf = tiny.make_hf_model()
    ck = tiny.quantize_hf_experts(hf)
    tiny.write_original_checkpoint(hf, ck, os.path.join(tmp, "hf"))
    convert(os.path.join(tmp, "hf"), os.path.join(tmp, "sp"), verbose=False)
    cfg, dense, store = load_converted(os.path.join(tmp, "sp"))
    model = InklingModel(cfg, dense, ReferenceExperts(store, cfg), "cpu", dtype=torch.float32)
    return hf, model, store


def hf_logits(hf, ids):
    with torch.no_grad():
        return hf(input_ids=ids[None], use_cache=False).logits[0].float()


def run_chunks(model, ids, chunks):
    s = model.new_session(max_len=64)
    outs, pos = [], 0
    for c in chunks:
        x = model.embed(ids[pos : pos + c])
        qpos = torch.arange(pos, pos + c)
        h = model.forward(s, x, qpos, kv_len=pos + c)
        outs.append(model.lm_head(h))
        pos += c
    return torch.cat(outs)


def test_equivalence():
    torch.manual_seed(1)
    with tempfile.TemporaryDirectory() as tmp:
        hf, model, _ = build(tmp)
        ids = torch.randint(0, 290, (30,))
        ref = hf_logits(hf, ids)
        # prefill a blocchi irregolari + decode token per token (il ring sliding da 8 si riavvolge più volte)
        for chunks in ([30], [11, 5, 1, 1, 12], [1] * 30, [3, 17, 1, 1, 1, 7]):
            got = run_chunks(model, ids, chunks)
            err = (got - ref).abs().max().item()
            print(f"chunks={chunks}: max |diff| = {err:.2e}  (scala logit {ref.abs().max().item():.2f})")
            assert err < 1e-3, err


def test_decode_attention_reference():
    """La specifica in torch del kernel CUDA di decode-attention, usata nel modello, dà gli stessi logit."""
    from seppia.model import decode_attention_ref

    torch.manual_seed(3)
    with tempfile.TemporaryDirectory() as tmp:
        hf, model, _ = build(tmp)
        model.decode_attn = decode_attention_ref
        ids = torch.randint(0, 290, (30,))
        ref = hf_logits(hf, ids)
        err = (run_chunks(model, ids, [5] + [1] * 25) - ref).abs().max().item()
        print(f"decode_attention_ref: max |diff| = {err:.2e}")
        assert err < 1e-3


if __name__ == "__main__":
    test_equivalence()
    test_decode_attention_reference()
    print("OK")
