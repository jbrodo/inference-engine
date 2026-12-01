"""Conversione del checkpoint Hugging Face di Inkling 2 Mini nel formato Seppia.

Il caricatore di transformers dequantizza tutti gli esperti in BF16 (~52 GB): impossibile su 12 GB di VRAM e
scomodo anche con 64 GB di RAM. Qui leggiamo i tensori uno alla volta e:

* rinominiamo i tensori densi con le stesse regole di transformers (così i nomi coincidono con il modeling HF);
* teniamo gli esperti quantizzati (NVFP4 / MXFP8) e li impacchettiamo in `experts.bin`, un record contiguo per
  esperto, pronto per mmap, copie DMA verso la GPU e kernel CPU.

Output:
    dense.safetensors   tensori non-esperti del modello di testo (nomi canonici, senza prefisso)
    experts.bin         record degli esperti, layer per layer
    seppia.json         configurazione testo + metadati degli esperti
    + file del tokenizer copiati dal checkpoint
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import time
from collections import defaultdict

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .formats import MXFP8, NVFP4, ExpertLayout, pack_record

TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "chat_template.json",
    "generation_config.json",
    "config.json",
    "preprocessor_config.json",
    "processor_config.json",
)

_EXPERT_RE = re.compile(r"layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$")
_TEXT_PREFIXES = ("model.language_model.", "model.")


def _canonical(name: str) -> str | None:
    """Nome HF -> nome canonico Seppia; None per tensori non testuali (visione)."""
    if name.startswith("lm_head."):
        return name
    for p in _TEXT_PREFIXES:
        if name.startswith(p):
            rest = name[len(p) :]
            if rest.startswith(("vision_tower.", "visual.", "multi_modal_projector.")):
                return None
            return rest
    return None


def _build_renamer(model_dir: str):
    from transformers import AutoConfig
    from transformers.conversion_mapping import get_model_conversion_mapping
    from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key

    config = AutoConfig.from_pretrained(model_dir)
    if config.model_type == "inkling2_loop":
        from transformers import Inkling2LoopForConditionalGeneration as cls
    elif config.model_type == "inkling2_loop_text":
        from transformers import Inkling2LoopForCausalLM as cls
    else:
        raise SystemExit(f"model_type '{config.model_type}' non supportato: serve Inkling 2 Mini (inkling2_loop)")
    with torch.device("meta"):
        model = cls(config)
    transforms = get_model_conversion_mapping(model)
    renamings = [t for t in transforms if isinstance(t, WeightRenaming)]
    converters = [t for t in transforms if isinstance(t, WeightConverter)]
    meta_sd = model.state_dict()

    def rename(key: str) -> str:
        new, _ = rename_source_key(key, renamings, converters, model.base_model_prefix, meta_sd)
        return new

    text_config = config.get_text_config()
    return rename, text_config, meta_sd


def _expert_component(key: str) -> str:
    for suffix in ("_weight_outer_scale_denominator", "_weight_amax", "_weight_scale", "_weight"):
        if key.endswith(suffix):
            return suffix[1:]
    if key.endswith((".gate_up_proj", ".down_proj")):
        return "dense"  # esperti già in float (checkpoint BF16)
    raise ValueError(f"componente esperto sconosciuto: {key}")


def _as_u8(t: torch.Tensor) -> torch.Tensor:
    if t.element_size() != 1:
        raise ValueError(f"atteso tensore a 1 byte, trovato {t.dtype}")
    return t.contiguous().view(torch.uint8)


def _per_expert(t: torch.Tensor | None, E: int) -> torch.Tensor:
    if t is None:
        return torch.ones(E)
    t = t.float().reshape(-1)
    return t.expand(E).clone() if t.numel() == 1 else t[:E].clone()


def _pack_layer(comps: dict[str, dict[str, torch.Tensor]], H: int, I: int, E: int):
    """comps: {'gate_up_proj': {...}, 'down_proj': {...}} -> (fmt, records u8[E, rec], factors[E, 2])."""
    gu, dn = comps["gate_up_proj"], comps["down_proj"]
    if "dense" in gu:
        raise SystemExit(
            "Esperti non quantizzati nel checkpoint: usa il checkpoint ufficiale NVFP4/MXFP8 "
            "(thinkingmachines/Inkling-2-Mini)."
        )
    fmt = NVFP4 if "weight_amax" in gu else MXFP8
    layout = ExpertLayout(fmt, H, I)
    layout.check()
    records = torch.empty(E, layout.record_bytes, dtype=torch.uint8)
    factors = torch.ones(E, 2)
    if fmt == NVFP4:
        factors[:, 0] = _per_expert(gu["weight_amax"], E) / _per_expert(gu.get("weight_outer_scale_denominator"), E)
        factors[:, 1] = _per_expert(dn["weight_amax"], E) / _per_expert(dn.get("weight_outer_scale_denominator"), E)
    gw, gs, dw, ds = (_as_u8(x) for x in (gu["weight"], gu["weight_scale"], dn["weight"], dn["weight_scale"]))
    for e in range(E):
        records[e] = pack_record(layout, {"gu_w": gw[e], "gu_s": gs[e], "dn_w": dw[e], "dn_s": ds[e]})
    return fmt, layout, records, factors


def _weight_files(model_dir: str) -> list[str]:
    """I file dei pesi del modello: quelli elencati nell'indice, se c'è (come fa transformers).

    La cartella può contenere altri .safetensors, per esempio `mtp.safetensors`, che non fanno parte del modello.
    """
    index = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            names = set(json.load(f)["weight_map"].values())
        files = sorted(os.path.join(model_dir, n) for n in names)
    else:
        files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not files:
        raise SystemExit(f"nessun file .safetensors in {model_dir}")
    return files


def convert(model_dir: str, out_dir: str, verbose: bool = True) -> None:
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    rename, tc, _ = _build_renamer(model_dir)
    H, I, E, L = tc.hidden_size, tc.moe_intermediate_size, tc.n_routed_experts, tc.num_hidden_layers

    files = _weight_files(model_dir)

    dense: dict[str, torch.Tensor] = {}
    merge_sources: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
    pending: dict[int, dict[str, dict[str, torch.Tensor]]] = defaultdict(lambda: defaultdict(dict))
    layer_meta: list[dict | None] = [None] * L
    factors_all = torch.ones(L, E, 2)
    experts_path = os.path.join(out_dir, "experts.bin")

    fout = open(experts_path, "wb")
    state = {"next": 0, "offset": 0}

    def complete(p, strict: bool) -> bool:
        for x in ("gate_up_proj", "down_proj"):
            c = p.get(x, {})
            if "weight" not in c or "weight_scale" not in c:
                return False
            if strict and "weight_amax" in c and "weight_outer_scale_denominator" not in c:
                return False
        if strict and ("weight_amax" in p["gate_up_proj"]) != ("weight_amax" in p["down_proj"]):
            return False
        return True

    def flush(strict: bool) -> None:
        while state["next"] < L and state["next"] in pending and complete(pending[state["next"]], strict):
            li = state["next"]
            fmt, layout, records, factors = _pack_layer(pending.pop(li), H, I, E)
            fout.write(records.numpy().tobytes())
            layer_meta[li] = {"fmt": fmt, "offset": state["offset"], "record_bytes": layout.record_bytes}
            factors_all[li] = factors
            state["offset"] += records.numel()
            state["next"] += 1
            if verbose:
                print(f"  layer {li:2d}: {fmt}  {records.numel() / 2**20:7.1f} MiB")

    for path in files:
        with safe_open(path, framework="pt") as f:
            for key in f.keys():
                new = rename(key)
                m = _EXPERT_RE.search(new)
                if m:
                    li, proj = int(m.group(1)), m.group(2)
                    # impacchettati appena il layer è completo (le parti possono stare in shard diversi)
                    pending[li][proj][_expert_component(key)] = f.get_tensor(key)
                    continue
                canon = _canonical(new)
                if canon is None:
                    continue
                if canon.endswith("message_input.query") and key.endswith(
                    ("middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries")
                ):
                    merge_sources[canon][key.rsplit(".", 1)[-1]] = f.get_tensor(key)
                    continue
                t = f.get_tensor(key)
                if canon == "lm_head.weight":
                    t = t[: tc.unpadded_vocab_size]
                dense[canon] = t.contiguous()
        flush(strict=True)
    flush(strict=False)
    fout.close()
    if state["next"] != L:
        raise SystemExit(f"esperti del layer {state['next']} mancanti o incompleti nel checkpoint")

    for canon, srcs in merge_sources.items():
        q = srcs["middle_cycle_cross_pass_queries"].unflatten(0, (-1, 2))
        kv = srcs["middle_cycle_cross_pass_kv_queries"].unflatten(0, (-1, 2))
        dense[canon] = torch.cat([q[:, :1], kv, q[:, 1:]], dim=1).contiguous()

    dense["experts.factors"] = factors_all

    save_file(dense, os.path.join(out_dir, "dense.safetensors"))
    meta = {
        "format_version": 1,
        "text_config": tc.to_dict(),
        "experts": {"hidden": H, "inter": I, "num_experts": E, "layers": layer_meta, "file": "experts.bin"},
    }
    with open(os.path.join(out_dir, "seppia.json"), "w") as f:
        json.dump(meta, f, indent=1)
    for name in TOKENIZER_FILES:
        src = os.path.join(model_dir, name)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(out_dir, name))
    if verbose:
        dense_gb = sum(t.numel() * t.element_size() for t in dense.values()) / 1e9
        exp_gb = os.path.getsize(experts_path) / 1e9
        print(f"fatto in {time.time() - t0:.0f}s: densi {dense_gb:.2f} GB, esperti {exp_gb:.2f} GB -> {out_dir}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Converte Inkling 2 Mini (HF) nel formato Seppia")
    ap.add_argument("model_dir")
    ap.add_argument("out_dir")
    a = ap.parse_args(argv)
    convert(a.model_dir, a.out_dir)


if __name__ == "__main__":
    main()
