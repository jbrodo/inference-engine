"""Ricompressione degli esperti MXFP8 in NVFP4 su un modello già convertito.

I layer 20-23 del checkpoint ufficiale hanno gli esperti in MXFP8 (8,25 bit per peso, 1 GB a layer) mentre gli altri
sono in NVFP4 (4,5 bit, 0,55 GB). Ricomprimerli dimezza i byte che la CPU legge per quei layer e libera spazio in
VRAM, al costo di un errore di quantizzazione che va misurato (`seppia requant` stampa l'errore sui pesi).

Crea una copia: il modello di partenza non viene toccato.
"""

from __future__ import annotations

import json
import os
import shutil
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .formats import MXFP8, NVFP4, ExpertLayout, dequant_mxfp8, dequant_nvfp4, pack_record, quantize_nvfp4, record_view


def requantize_record(src: ExpertLayout, rec: torch.Tensor, dst: ExpertLayout):
    """Un esperto MXFP8 -> record NVFP4. Ritorna (record, [fattore gate_up, fattore down], errore relativo massimo)."""
    parts, factors, worst = {}, [], 0.0
    for tag, rows, cols in (("gu", 2 * src.inter, src.hidden), ("dn", src.hidden, src.inter)):
        w = dequant_mxfp8(record_view(src, rec, f"{tag}_w"), record_view(src, rec, f"{tag}_s"))
        packed, scale, factor = quantize_nvfp4(w)
        new = dequant_nvfp4(packed, scale, factor)
        worst = max(worst, ((new - w).norm() / w.norm()).item())
        parts[f"{tag}_w"], parts[f"{tag}_s"] = packed, scale
        factors.append(factor)
    return pack_record(dst, parts), factors, worst


def requant(src_dir: str, dst_dir: str, layers: set[int] | None = None, verbose: bool = True) -> dict:
    """Copia `src_dir` in `dst_dir` ricomprimendo in NVFP4 gli esperti MXFP8 (tutti, o solo `layers`)."""
    t0 = time.time()
    with open(os.path.join(src_dir, "seppia.json")) as f:
        meta = json.load(f)
    em = meta["experts"]
    H, I, E = em["hidden"], em["inter"], em["num_experts"]
    os.makedirs(dst_dir, exist_ok=True)
    dense = load_file(os.path.join(src_dir, "dense.safetensors"))
    all_factors = dense["experts.factors"].clone()
    mm = np.memmap(os.path.join(src_dir, em["file"]), dtype=np.uint8, mode="r")
    nv_layout = ExpertLayout(NVFP4, H, I)
    new_layers, offset, errors = [], 0, {}
    with open(os.path.join(dst_dir, em["file"]), "wb") as out:
        for li, l in enumerate(em["layers"]):
            arr = mm[l["offset"] : l["offset"] + E * l["record_bytes"]].reshape(E, l["record_bytes"])
            if l["fmt"] == MXFP8 and (layers is None or li in layers):
                src_layout = ExpertLayout(MXFP8, H, I)
                recs = torch.empty(E, nv_layout.record_bytes, dtype=torch.uint8)
                worst = 0.0
                for e in range(E):
                    recs[e], fac, err = requantize_record(src_layout, torch.from_numpy(np.array(arr[e])), nv_layout)
                    all_factors[li, e] = torch.tensor(fac)
                    worst = max(worst, err)
                out.write(recs.numpy().tobytes())
                new_layers.append({"fmt": NVFP4, "offset": offset, "record_bytes": nv_layout.record_bytes})
                offset += recs.numel()
                errors[li] = worst
                if verbose:
                    print(f"  layer {li:2d}: MXFP8 -> NVFP4, errore relativo massimo sui pesi {worst:.3f} "
                          f"({recs.numel() / 2**20:.0f} MiB invece di {arr.size / 2**20:.0f})", flush=True)
            else:
                out.write(np.ascontiguousarray(arr).tobytes())
                new_layers.append({"fmt": l["fmt"], "offset": offset, "record_bytes": l["record_bytes"]})
                offset += arr.size
    dense["experts.factors"] = all_factors
    save_file(dense, os.path.join(dst_dir, "dense.safetensors"))
    meta["experts"]["layers"] = new_layers
    with open(os.path.join(dst_dir, "seppia.json"), "w") as f:
        json.dump(meta, f, indent=1)
    for name in os.listdir(src_dir):  # tokenizer, configurazioni, profilo di routing
        if name not in ("seppia.json", "dense.safetensors", em["file"]) and os.path.isfile(os.path.join(src_dir, name)):
            shutil.copy(os.path.join(src_dir, name), os.path.join(dst_dir, name))
    if verbose:
        total = sum(os.path.getsize(os.path.join(dst_dir, f)) for f in (em["file"], "dense.safetensors"))
        print(f"fatto in {time.time() - t0:.0f}s: esperti {offset / 1e9:.2f} GB -> {dst_dir} ({total / 1e9:.2f} GB totali)")
    return errors
