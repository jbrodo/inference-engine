"""Backend esperti di riferimento in torch puro (test e fallback senza estensioni compilate)."""

from __future__ import annotations

import torch

from .formats import dequant_record, expert_forward_reference


class ReferenceExperts:
    def __init__(self, store, cfg, device="cpu"):
        self.store, self.cfg, self.device = store, cfg, torch.device(device)
        self.cache = {}

    def _weights(self, li, e):
        key = (li, e)
        if key not in self.cache:
            rec = self.store.records[li][e].to(self.device)
            f = self.store.factors[li, e].tolist()
            self.cache[key] = dequant_record(self.store.layouts[li], rec, f)
        return self.cache[key]

    def run(self, li, x, idx, wts):
        out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        idx_c, w_c = idx.cpu(), wts.float()
        for e in idx_c.unique().tolist():
            tok, kk = torch.where(idx_c == e)
            gu, dn = self._weights(li, e)
            y = expert_forward_reference(x[tok], gu, dn, self.cfg.mlp_gate_softcap, self.cfg.mlp_up_softcap)
            out.index_add_(0, tok.to(x.device), y * w_c[tok, kk, None])
        return out.to(x.dtype)
