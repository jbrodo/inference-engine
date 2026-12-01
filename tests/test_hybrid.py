"""MoE ibrido (metà esperti 'in VRAM', metà su CPU con il kernel C++) contro il riferimento, su CPU."""

import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(__file__))
import test_model as TM  # noqa: E402

from seppia.ext import cpu_ext  # noqa: E402
from seppia.loader import load_converted  # noqa: E402
from seppia.model import InklingModel  # noqa: E402
from seppia.moe import HybridExperts, Placement, choose_experts  # noqa: E402


def test_hybrid():
    torch.manual_seed(2)
    with tempfile.TemporaryDirectory() as tmp:
        hf, ref_model, store = TM.build(tmp)
        cfg, dense, store = load_converted(os.path.join(tmp, "sp"))
        # budget = metà degli esperti
        half = sum(l.record_bytes for l in store.layouts) * store.num_experts // 2
        chosen, cap = choose_experts(cfg, store, half)
        pl = Placement(cfg, store, chosen, cap)
        print("esperti in 'VRAM':", pl.num_gpu, "di", store.num_layers * store.num_experts)
        # i layer del loop devono avere la precedenza (eseguiti 3 volte)
        loop = range(cfg.loop_layer_index_start, cfg.loop_layer_index_end)
        assert all((pl.slot_map[li] >= 0).all() for li in loop)
        hyb = HybridExperts(cfg, store, "cpu", pl, cpu_ext=cpu_ext(), stream_min_tokens=4)
        model = InklingModel(cfg, dense, hyb, "cpu", dtype=torch.float32)
        ids = torch.randint(0, 290, (44,))
        ref = TM.hf_logits(hf, ids)
        for chunks in ([44], [9, 1, 1, 33], [1] * 44):  # 44*2 > 64 -> percorso prefill
            got = TM.run_chunks(model, ids, chunks)
            rel = ((got - ref).norm() / ref.norm()).item()
            agree = (got.argmax(-1) == ref.argmax(-1)).float().mean().item()
            print(f"chunks={chunks[:6]}...: errore relativo {rel:.2e}, argmax uguale {agree:.0%}")
            assert rel < 1e-4 and agree == 1.0
        # stabilità degli slot quando si ripianifica
        counts = hyb.counts.cpu().numpy()
        chosen2, cap2 = choose_experts(cfg, store, None, counts, capacity=cap)  # come Engine.replan
        pl2 = Placement(cfg, store, chosen2, cap, prev=pl.slot_map)
        kept = ((pl.slot_map >= 0) & (pl2.slot_map == pl.slot_map)).sum()
        print("ripianificazione: esperti che restano nello stesso slot:", int(kept))
        moved = hyb.apply_placement(pl2)
        got = TM.run_chunks(model, ids, [44])
        assert ((got - ref).norm() / ref.norm()).item() < 1e-4
        print("byte spostati:", moved)


if __name__ == "__main__":
    test_hybrid()
    print("OK")
