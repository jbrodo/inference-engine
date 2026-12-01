"""Formati di quantizzazione degli esperti di Inkling 2 (NVFP4 e MXFP8) e layout del record Seppia.

Formato del checkpoint (vedi transformers `Inkling2LoopDequantizeExperts`):

* NVFP4: due codici E2M1 per byte (elemento pari nel nibble basso), una scala FP8 E4M3 ogni 16 valori lungo le
  colonne e un fattore per esperto `amax / outer_scale_denominator`.
* MXFP8: valori FP8 E4M3 con una scala E8M0 (potenza di due, `2 ** (s - 127)`) ogni 32 valori.

Le righe di `gate_up` sono interlacciate nel checkpoint: riga 2j = gate j, riga 2j+1 = up j. Seppia mantiene
l'interlacciamento perché permette al kernel di calcolare gate e up della stessa coppia e applicare SwiGLU subito.

Record di un esperto (byte contigui, ogni sezione allineata a 256 byte):

    [gu_w | gu_s | dn_w | dn_s]

* NVFP4: gu_w u8[2I, H/2], gu_s e4m3[2I, H/16], dn_w u8[H, I/2], dn_s e4m3[H, I/16]
* MXFP8: gu_w e4m3[2I, H],  gu_s e8m0[2I, H/32], dn_w e4m3[H, I],   dn_s e8m0[H, I/32]

Il fattore per esperto (solo NVFP4) è salvato a parte in `factors[L, E, 2]` (gate_up, down).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

NVFP4 = "nvfp4"
MXFP8 = "mxfp8"
FORMATS = (NVFP4, MXFP8)
FORMAT_ID = {NVFP4: 0, MXFP8: 1}

E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
ALIGN = 256


def _align(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) // a * a


@dataclass(frozen=True)
class ExpertLayout:
    fmt: str
    hidden: int  # H
    inter: int  # I

    @property
    def group(self) -> int:
        return 16 if self.fmt == NVFP4 else 32

    def _w_bytes(self, rows: int, cols: int) -> int:
        return rows * cols // 2 if self.fmt == NVFP4 else rows * cols

    def _s_bytes(self, rows: int, cols: int) -> int:
        return rows * cols // self.group

    @property
    def sections(self) -> dict[str, tuple[int, int, tuple[int, int]]]:
        """nome -> (offset, nbytes, shape in byte)."""
        H, I = self.hidden, self.inter
        gu_rows, gu_cols, dn_rows, dn_cols = 2 * I, H, H, I
        out, off = {}, 0
        for name, rows, cols, kind in (
            ("gu_w", gu_rows, gu_cols, "w"),
            ("gu_s", gu_rows, gu_cols, "s"),
            ("dn_w", dn_rows, dn_cols, "w"),
            ("dn_s", dn_rows, dn_cols, "s"),
        ):
            nbytes = self._w_bytes(rows, cols) if kind == "w" else self._s_bytes(rows, cols)
            width = nbytes // rows
            out[name] = (off, nbytes, (rows, width))
            off = _align(off + nbytes)
        return out

    @property
    def record_bytes(self) -> int:
        last = list(self.sections.values())[-1]
        return _align(last[0] + last[1])

    def check(self) -> None:
        g = self.group
        if self.hidden % g or self.inter % g:
            raise ValueError(f"H={self.hidden} e I={self.inter} devono essere multipli di {g} per {self.fmt}")


# --------------------------------------------------------------------------------------------------------------
# Conversioni elementari
# --------------------------------------------------------------------------------------------------------------


def e4m3_bytes_to_float(b: torch.Tensor) -> torch.Tensor:
    """Byte E4M3 (uint8) -> float32, esatto (subnormali inclusi, NaN ignorato)."""
    return b.view(torch.float8_e4m3fn).float() if b.dtype == torch.uint8 else b.float()


def e8m0_to_float(s: torch.Tensor) -> torch.Tensor:
    return torch.exp2(s.float() - 127.0)


def _e2m1_lut(device) -> torch.Tensor:
    return torch.tensor(E2M1_VALUES, dtype=torch.float32, device=device)


def unpack_e2m1(packed: torch.Tensor) -> torch.Tensor:
    """u8[..., C/2] -> float32[..., C] (nibble basso = elemento pari)."""
    lut = _e2m1_lut(packed.device)
    p = packed.long()
    return torch.stack((lut[p & 0xF], lut[p >> 4]), dim=-1).flatten(-2)


def dequant_nvfp4(w: torch.Tensor, s: torch.Tensor, factor: float | torch.Tensor = 1.0) -> torch.Tensor:
    vals = unpack_e2m1(w)  # [R, C]
    R, C = vals.shape
    scales = e4m3_bytes_to_float(s).view(R, C // 16)
    return (vals.view(R, C // 16, 16) * scales[..., None]).view(R, C) * factor


def dequant_mxfp8(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    vals = e4m3_bytes_to_float(w)
    R, C = vals.shape
    return (vals.view(R, C // 32, 32) * e8m0_to_float(s).view(R, C // 32)[..., None]).view(R, C)


# --------------------------------------------------------------------------------------------------------------
# Quantizzazione (per test, e per eventuali checkpoint BF16)
# --------------------------------------------------------------------------------------------------------------


def quantize_nvfp4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    """float[R, C] -> (u8[R, C/2], e4m3 bytes[R, C/16], fattore). Schema NVFP4 standard (amax / (6*448))."""
    x = x.float()
    R, C = x.shape
    amax = x.abs().max().clamp(min=1e-12)
    factor = float(amax / (6.0 * 448.0))
    xs = (x / factor).view(R, C // 16, 16)
    bmax = xs.abs().amax(-1)
    scale = (bmax / 6.0).clamp(min=2.0**-9).to(torch.float8_e4m3fn)
    sf = scale.float()
    q = xs / sf[..., None]
    # livello E2M1 più vicino: soglie a metà fra i valori; un valore esattamente a metà va al livello minore
    idx = torch.bucketize(q.abs().contiguous(), torch.tensor(E2M1_MIDPOINTS, device=x.device))
    code = idx + 8 * (q < 0).long()
    code = code.view(R, C)
    packed = (code[:, 0::2] | (code[:, 1::2] << 4)).to(torch.uint8)
    return packed, scale.view(torch.uint8).view(R, C // 16), factor


def quantize_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.float()
    R, C = x.shape
    xs = x.view(R, C // 32, 32)
    bmax = xs.abs().amax(-1).clamp(min=2.0**-120)
    e = torch.ceil(torch.log2(bmax / 448.0)).clamp(-127, 127)
    s = (e + 127).to(torch.uint8)
    q = (xs / torch.exp2(e)[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q.view(torch.uint8).view(R, C), s


# --------------------------------------------------------------------------------------------------------------
# Record
# --------------------------------------------------------------------------------------------------------------


def pack_record(layout: ExpertLayout, parts: dict[str, torch.Tensor]) -> torch.Tensor:
    rec = torch.zeros(layout.record_bytes, dtype=torch.uint8)
    for name, (off, nbytes, _) in layout.sections.items():
        t = parts[name].contiguous().view(torch.uint8).reshape(-1)
        if t.numel() != nbytes:
            raise ValueError(f"{name}: attesi {nbytes} byte, trovati {t.numel()}")
        rec[off : off + nbytes] = t
    return rec


def record_view(layout: ExpertLayout, rec: torch.Tensor, name: str) -> torch.Tensor:
    off, nbytes, shape = layout.sections[name]
    return rec[off : off + nbytes].view(shape)


def dequant_record(layout: ExpertLayout, rec: torch.Tensor, factors=(1.0, 1.0)) -> tuple[torch.Tensor, torch.Tensor]:
    """Record -> (gate_up float[2I, H] interlacciato, down float[H, I])."""
    v = lambda n: record_view(layout, rec, n)  # noqa: E731
    if layout.fmt == NVFP4:
        gu = dequant_nvfp4(v("gu_w"), v("gu_s"), factors[0])
        dn = dequant_nvfp4(v("dn_w"), v("dn_s"), factors[1])
    else:
        gu = dequant_mxfp8(v("gu_w"), v("gu_s"))
        dn = dequant_mxfp8(v("dn_w"), v("dn_s"))
    return gu, dn


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x / cap) * cap


def expert_forward_reference(x, gu, dn, gate_cap, up_cap):
    """x float[T, H]; gu float[2I, H] interlacciato; dn float[H, I]. Ritorna float[T, H]."""
    h = x.float() @ gu.float().t()
    g, u = h[:, 0::2], h[:, 1::2]
    a = softcap(g, gate_cap) * torch.sigmoid(g) * softcap(u, up_cap)
    return a @ dn.float().t()
