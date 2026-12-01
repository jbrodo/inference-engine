"""Caricamento del formato Seppia: configurazione, pesi densi e store degli esperti (mmap)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
import torch
from safetensors.torch import load_file

from .formats import ExpertLayout
from .model import TextConfig


@dataclass
class ExpertStore:
    """Tutti gli esperti in RAM (mmap del file, opzionalmente copiati in memoria pinned)."""

    layouts: list[ExpertLayout]
    records: list[torch.Tensor]  # per layer: u8[E, record_bytes] (CPU)
    factors: torch.Tensor  # [L, E, 2] fp32
    num_experts: int

    @property
    def num_layers(self) -> int:
        return len(self.layouts)

    def nbytes(self) -> int:
        return sum(r.numel() for r in self.records)

    def pin(self) -> bool:
        """Copia gli esperti in memoria pinned (DMA veloce verso la GPU). Ritorna False se non possibile."""
        if not torch.cuda.is_available():
            return False
        try:
            pinned = []
            for r in self.records:
                p = torch.empty(r.shape, dtype=r.dtype, pin_memory=True)
                p.copy_(r)
                pinned.append(p)
            self.records = pinned
            return True
        except RuntimeError:
            return False


def load_converted(path: str, load_experts: bool = True):
    with open(os.path.join(path, "seppia.json")) as f:
        meta = json.load(f)
    cfg = TextConfig(meta["text_config"])
    dense = load_file(os.path.join(path, "dense.safetensors"))
    factors = dense.pop("experts.factors").float()
    em = meta["experts"]
    layouts = [ExpertLayout(l["fmt"], em["hidden"], em["inter"]) for l in em["layers"]]
    records = []
    if load_experts:
        # copy-on-write: le pagine restano condivise con la page cache finché non vengono scritte (mai)
        mm = np.memmap(os.path.join(path, em["file"]), dtype=np.uint8, mode="c")
        for l, lay in zip(em["layers"], layouts):
            n = em["num_experts"] * l["record_bytes"]
            arr = mm[l["offset"] : l["offset"] + n].reshape(em["num_experts"], l["record_bytes"])
            records.append(torch.from_numpy(arr))
    store = ExpertStore(layouts=layouts, records=records, factors=factors, num_experts=em["num_experts"])
    return cfg, dense, store
