"""Pesi densi int8 per riga (W8A16) per il decode.

Attention, gate di uscita e lm_head sono i pesi densi riletti per ogni applicazione di layer (48 per token): in bf16
pesano 2,3 GB. In int8, con una scala fp32 per riga, si leggono la metà dei byte e si liberano circa 1,2 GB di VRAM
per altri esperti. Con più token insieme (prefill) il peso si decomprime al volo e si usa la GEMM bf16.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

# nomi (suffissi) dei pesi che si quantizzano
QUANTIZED = ("q_proj.linear.weight", "k_proj.linear.weight", "v_proj.linear.weight", "o_proj.linear.weight",
             "o_proj.gate_proj.weight", "lm_head.weight")


def quantize_rows(w: torch.Tensor, chunk: int = 16384) -> tuple[torch.Tensor, torch.Tensor]:
    """w [N, K] -> (q int8 [N, K], scala fp32 [N]); scala = massimo assoluto della riga / 127."""
    N, K = w.shape
    q = torch.empty(N, K, dtype=torch.int8, device=w.device)
    scale = torch.empty(N, dtype=torch.float32, device=w.device)
    for i in range(0, N, chunk):  # a blocchi: la copia fp32 di lm_head da sola pesa 1,8 GB
        block = w[i : i + chunk].float()
        s = (block.abs().amax(1) / 127.0).clamp(min=1e-12)
        q[i : i + chunk] = torch.round(block / s[:, None]).clamp_(-127, 127).to(torch.int8)
        scale[i : i + chunk] = s
    return q, scale


@torch.library.custom_op("seppia::w8_linear", mutates_args=())
def w8_linear(x: torch.Tensor, q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """x bf16 [1, K] -> bf16 [1, N]. Kernel CUDA: vedi csrc/cuda/w8.cu."""
    from .ext import cuda_ext

    return cuda_ext().w8_gemv(x, q, scale)


@w8_linear.register_fake
def _(x, q, scale):
    return x.new_empty(x.shape[0], q.shape[0])


class Q8:
    """Peso [N, K] int8 con scala per riga. `linear(x, Q8)` lo usa al posto di `F.linear(x, w)`."""

    def __init__(self, q: torch.Tensor, scale: torch.Tensor):
        self.q, self.scale = q, scale

    @classmethod
    def from_weight(cls, w: torch.Tensor) -> "Q8":
        return cls(*quantize_rows(w))

    @property
    def nbytes(self) -> int:
        return self.q.numel() + 4 * self.scale.numel()

    def dequantize(self, dtype=torch.bfloat16) -> torch.Tensor:
        return (self.q.float() * self.scale[:, None]).to(dtype)

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(torch.bfloat16)
        if x.shape[0] == 1 and x.is_cuda and self.q.shape[1] <= 3072:
            return torch.ops.seppia.w8_linear(x.contiguous(), self.q, self.scale)
        return F.linear(x, self.dequantize())  # prefill: GEMM bf16 sul peso decompresso (temporaneo)


def quantize_model_weights(weights: dict) -> int:
    """Sostituisce in `weights` i pesi densi con Q8. Ritorna i byte risparmiati."""
    saved = 0
    for name in list(weights):
        if name.endswith(QUANTIZED) and weights[name].dim() == 2 and weights[name].shape[1] % 16 == 0:
            w = weights[name]
            q8 = Q8.from_weight(w)
            saved += w.numel() * w.element_size() - q8.nbytes
            weights[name] = q8
    return saved
