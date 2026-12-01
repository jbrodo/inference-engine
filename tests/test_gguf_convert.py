"""Convertitore GGUF -> Seppia, verificato contro un modello convertito dal checkpoint originale.

Servono due file grandi, quindi i test si saltano se non sono indicati:
    SEPPIA_TEST_GGUF=/percorso/Inkling-2-Mini-UD-IQ3_XXS.gguf
    SEPPIA_TEST_MODEL=~/models/inkling-seppia        (cartella prodotta da `seppia convert`)
Lo stesso modello in due formati: i tensori non quantizzati devono coincidere, gli altri differire solo per l'errore di
quantizzazione del tipo con cui sono salvati nel GGUF.
"""

import os
import sys

import pytest
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

GGUF = os.environ.get("SEPPIA_TEST_GGUF")
MODEL = os.path.expanduser(os.environ.get("SEPPIA_TEST_MODEL", ""))
pytestmark = pytest.mark.skipif(not (GGUF and os.path.isfile(GGUF) and os.path.isdir(MODEL)),
                                reason="indica SEPPIA_TEST_GGUF e SEPPIA_TEST_MODEL")

# errore relativo massimo atteso per tipo (la ricodifica in bf16 aggiunge circa 0,4%)
TOLERANCE = {"F32": 0.01, "BF16": 0.01, "F16": 0.01, "Q8_0": 0.02, "Q6_K": 0.05, "Q5_K": 0.10, "Q4_K": 0.20}


def test_text_config_matches_reference():
    import json

    import gguf

    from seppia.gguf_convert import text_config

    mine = text_config(gguf.GGUFReader(GGUF))
    ref = json.load(open(os.path.join(MODEL, "seppia.json")))["text_config"]
    for key, value in mine.items():
        if key in ref and ref[key] is not None:
            if isinstance(value, float):
                assert abs(value - ref[key]) < 1e-5 * max(1.0, abs(value)), (key, value, ref[key])
            elif key != "loop_config":
                assert value == ref[key], (key, value, ref[key])
    for key in ("core_start", "core_end", "num_passes"):
        assert mine["loop_config"][key] == ref["loop_config"][key]


def test_dense_tensors_match_reference():
    import gguf

    from seppia.gguf_convert import convert_dense, text_config

    reader = gguf.GGUFReader(GGUF)
    kinds = {}
    got = convert_dense(reader, text_config(reader), verbose=False, kinds=kinds)
    worst = {}
    with safe_open(os.path.join(MODEL, "dense.safetensors"), framework="pt") as f:
        ref_keys = {k for k in f.keys() if k != "experts.factors"}
        assert set(got) == ref_keys, (sorted(set(got) ^ ref_keys)[:8])
        for name in sorted(got):
            a, b = got[name].float(), f.get_tensor(name).float()
            assert a.shape == b.shape, (name, tuple(a.shape), tuple(b.shape))
            err = ((a - b).norm() / b.norm().clamp(min=1e-12)).item()
            worst[name] = err
    bad = {n: (kinds[n], round(e, 4)) for n, e in worst.items() if e >= TOLERANCE[kinds[n]]}
    assert not bad, dict(list(bad.items())[:8])
    assert all(e < 0.01 for n, e in worst.items() if kinds[n] in ("F32", "BF16")), "i tensori non quantizzati devono coincidere"
    by_type = {}
    for n, e in worst.items():
        by_type[kinds[n]] = max(by_type.get(kinds[n], 0.0), e)
    print(f"{len(worst)} tensori densi; errore relativo massimo per tipo GGUF: " +
          ", ".join(f"{k} {v:.4f}" for k, v in sorted(by_type.items())))


def test_experts_match_reference():
    """Esperti campione: dal GGUF si ricostruiscono gli stessi pesi del checkpoint originale (a meno della quantizzazione)."""
    import json

    import gguf

    from seppia.formats import dequant_record
    from seppia.gguf_convert import expert_matrices
    from seppia.loader import load_converted

    reader = gguf.GGUFReader(GGUF)
    by_name = {t.name: t for t in reader.tensors}
    cfg, _, store = load_converted(MODEL)
    H, I = cfg.hidden_size, cfg.moe_intermediate_size
    meta = json.load(open(os.path.join(MODEL, "seppia.json")))["experts"]
    results = []
    # layer con formati diversi: NVFP4 con fattore (0, 8), IQ4_NL senza fattore dall'originale MXFP8 (21), loop (12)
    for li, e in ((0, 0), (0, 77), (8, 5), (12, 127), (21, 3), (23, 100)):
        gu, dn = expert_matrices(by_name, li, e, H, I)
        ref_gu, ref_dn = dequant_record(store.layouts[li], store.records[li][e], store.factors[li, e].tolist())
        for name, a, b in (("gate_up", gu, ref_gu), ("down", dn, ref_dn)):
            err = ((a - b).norm() / b.norm()).item()
            cos = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
            results.append((li, e, name, by_name[f"blk.{li}.ffn_{'gate_up' if name == 'gate_up' else 'down'}_exps.weight"].tensor_type.name, err, cos))
            # scambiare gate/up o l'orientamento darebbe un errore vicino a 1,4 e una correlazione vicina a 0
            assert cos > 0.9 and err < 0.45, (li, e, name, err, cos)
    for r in results:
        print(f"layer {r[0]:2d} esperto {r[1]:3d} {r[2]:8s} {r[3]:8s} errore {r[4]:.3f} correlazione {r[5]:.3f}")
