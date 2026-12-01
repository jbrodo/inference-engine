"""Campionamento dei token."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class SamplingParams:
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    seed: int | None = None


def sample(logits: torch.Tensor, sp: SamplingParams, history: list[int] | None = None, generator=None) -> int:
    """logits f32[V] (sul device). Ritorna l'id del token."""
    logits = logits.float()
    if sp.repetition_penalty != 1.0 and history:
        ids = torch.tensor(sorted(set(history[-512:])), device=logits.device, dtype=torch.long)
        ids = ids[ids < logits.shape[0]]
        sel = logits[ids]
        logits[ids] = torch.where(sel > 0, sel / sp.repetition_penalty, sel * sp.repetition_penalty)
    if sp.temperature <= 0:
        return int(torch.argmax(logits))
    logits = logits / sp.temperature
    if sp.top_k and sp.top_k > 0:
        kth = torch.topk(logits, min(sp.top_k, logits.shape[0])).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    if sp.min_p > 0:
        probs = probs.masked_fill(probs < sp.min_p * probs.max(), 0.0)
    if sp.top_p < 1.0:
        sp_, si = torch.sort(probs, descending=True)
        cum = torch.cumsum(sp_, dim=-1)
        drop = cum - sp_ > sp.top_p
        sp_ = sp_.masked_fill(drop, 0.0)
        probs = torch.zeros_like(probs).scatter_(0, si, sp_)
    probs = probs / probs.sum()
    return int(torch.multinomial(probs, 1, generator=generator))
