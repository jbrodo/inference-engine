"""La decompressione degli esperti di Seppia coincide con quella del caricatore ufficiale di transformers.

Gli altri test costruiscono i pesi di riferimento con le funzioni di Seppia, quindi non possono accorgersi di un
errore nell'interpretazione del formato. Qui il checkpoint contiene byte casuali e le due letture sono indipendenti:
`from_pretrained` (transformers) da una parte, converter + `dequant_record` (Seppia) dall'altra.
"""

import json
import os
import sys
import tempfile

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(__file__))
import test_model as TM  # noqa: E402
import tiny  # noqa: E402

from seppia.convert import convert  # noqa: E402
from seppia.formats import MXFP8, NVFP4, dequant_record  # noqa: E402
from seppia.loader import load_converted  # noqa: E402
from seppia.model import InklingModel  # noqa: E402
from seppia.moe_ref import ReferenceExperts  # noqa: E402


def e4m3_codes(shape, low, high, g):
    """Byte E4M3 casuali di segno qualsiasi, con modulo (7 bit) in [low, high); 127 sarebbe NaN."""
    assert high <= 127
    magnitude = torch.randint(low, high, shape, generator=g)
    return (magnitude + 128 * torch.randint(0, 2, shape, generator=g)).to(torch.uint8)


def random_expert_checkpoint(num_layers, g):
    """Pesi compressi casuali nel formato del checkpoint originale: {layer: {nome: tensore}}."""
    E, H, I = (tiny.TEXT[k] for k in ("n_routed_experts", "hidden_size", "moe_intermediate_size"))
    out = {}
    for li in range(num_layers):
        ck = {}
        for tag, rows, cols in (("w13", 2 * I, H), ("w2", H, I)):
            if li in tiny.MXFP8_LAYERS:
                # tutti i codici finiti, subnormali compresi; scale E8M0 (potenze di due) diverse per gruppo
                ck[f"{tag}_weight"] = e4m3_codes((E, rows, cols), 0, 127, g).view(torch.float8_e4m3fn)
                ck[f"{tag}_weight_scale"] = torch.randint(115, 119, (E, rows, cols // 32), generator=g).to(torch.uint8)
            else:
                ck[f"{tag}_weight"] = torch.randint(0, 256, (E, rows, cols // 2), generator=g).to(torch.uint8)
                # scale E4M3 positive fra circa 0,25 e 4
                scale = torch.randint(0x28, 0x48, (E, rows, cols // 16), generator=g).to(torch.uint8)
                ck[f"{tag}_weight_scale"] = scale.view(torch.float8_e4m3fn)
                # fattore diverso per ogni esperto e per le due matrici
                ck[f"{tag}_weight_amax"] = 20 + 60 * torch.rand(E, generator=g)
                ck[f"{tag}_weight_outer_scale_denominator"] = torch.tensor(2688.0)
        out[li] = ck
    return out


def write_shard_index(path):
    """`from_pretrained` richiede l'indice quando il checkpoint è diviso in più file."""
    weight_map = {}
    for name in sorted(os.listdir(path)):
        if name.endswith(".safetensors"):
            with safe_open(os.path.join(path, name), framework="pt") as f:
                weight_map.update({k: name for k in f.keys()})
    with open(os.path.join(path, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f)


def write_unlisted_file(path):
    """Un .safetensors fuori dall'indice (come `mtp.safetensors`) con il nome di un peso vero: va ignorato."""
    with open(os.path.join(path, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    name = next(k for k in sorted(weight_map) if k.endswith("unembed.weight"))
    with safe_open(os.path.join(path, weight_map[name]), framework="pt") as f:
        shape = f.get_slice(name).get_shape()
    save_file({name: torch.zeros(shape)}, os.path.join(path, "mtp.safetensors"))


def test_dequant_matches_transformers():
    from transformers import Inkling2LoopForConditionalGeneration

    g = torch.Generator().manual_seed(7)
    with tempfile.TemporaryDirectory() as tmp:
        hf_dir, sp_dir = os.path.join(tmp, "hf"), os.path.join(tmp, "sp")
        base = tiny.make_hf_model()
        num_layers = tiny.TEXT["num_hidden_layers"]
        tiny.write_original_checkpoint(base, random_expert_checkpoint(num_layers, g), hf_dir)
        write_shard_index(hf_dir)
        write_unlisted_file(hf_dir)

        hf, info = Inkling2LoopForConditionalGeneration.from_pretrained(
            hf_dir, dtype=torch.float32, attn_implementation="eager", output_loading_info=True
        )
        hf.eval()
        # senza questo, pesi non caricati resterebbero casuali o a zero
        assert not info["missing_keys"] and not info["mismatched_keys"], info

        convert(hf_dir, sp_dir, verbose=False)
        cfg, dense, store = load_converted(sp_dir)
        assert {lay.fmt for lay in store.layouts} == {NVFP4, MXFP8}

        worst = 0.0
        for li, layer in enumerate(hf.model.language_model.layers):
            experts = layer.mlp.experts
            for e in range(store.num_experts):
                gu, dn = dequant_record(store.layouts[li], store.records[li][e], store.factors[li, e].tolist())
                # Seppia tiene gate e up interlacciati (righe 2j e 2j+1), transformers li separa
                ours = (torch.cat([gu[0::2], gu[1::2]]), dn)
                theirs = (experts.gate_up_proj[e].detach(), experts.down_proj[e].detach())
                for name, a, b in zip(("gate_up", "down"), ours, theirs):
                    assert a.shape == b.shape and b.abs().max() > 0, (li, e, name)
                    err = ((a - b).abs().max() / b.abs().max()).item()
                    worst = max(worst, err)
                    assert err < 1e-6, f"layer {li} ({store.layouts[li].fmt}), esperto {e}, {name}: errore {err:.2e}"
        print(f"pesi degli esperti: errore relativo massimo {worst:.2e}")

        # stesso checkpoint, forward completo
        model = InklingModel(cfg, dense, ReferenceExperts(store, cfg), "cpu", dtype=torch.float32)
        ids = torch.randint(0, 290, (30,), generator=g)
        ref = TM.hf_logits(hf, ids)
        got = TM.run_chunks(model, ids, [11, 5, 1, 1, 12])
        rel = ((got - ref).norm() / ref.norm()).item()
        print(f"logit: errore relativo {rel:.2e}")
        assert torch.isfinite(ref).all() and rel < 1e-4, rel


if __name__ == "__main__":
    test_dequant_matches_transformers()
    print("OK")
