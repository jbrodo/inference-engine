"""Forward di Inkling 2 Mini (inkling2_loop) reimplementato per l'inferenza.

Rispetto al modeling di transformers:

* cache statiche: ring buffer per i layer sliding-window, buffer lineare per i layer full-attention, stati delle
  short-convolution in fp32; nessuna allocazione che dipende dalla lunghezza nel decode, quindi il passo di decode
  è catturabile in CUDA graph (vedi `engine.py`);
* lo "sink" di attenzione è uno slot fisso di chiave/valore nulli (slot 0) il cui logit arriva dal bias: così si usa
  `scaled_dot_product_attention` (softmax in fp32 nel kernel) invece della versione eager;
* il bias di posizione relativa viene applicato solo dove è non nullo (distanza < rel_extent);
* il MoE è delegato a un backend esterno (GPU / CPU / ibrido).

L'equivalenza numerica con `Inkling2LoopForConditionalGeneration` è verificata in `tests/test_model.py`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .w8 import Q8, quantize_model_weights

SINK = -2
EMPTY = -1


def _round8(n: int) -> int:
    return (n + 7) // 8 * 8


class TextConfig:
    def __init__(self, d: dict):
        self.__dict__.update(d)
        if not getattr(self, "layer_types", None):
            self.layer_types = [
                "hybrid" if (i + 1) % 6 == 0 else "hybrid_sliding" for i in range(self.num_hidden_layers)
            ]
        lc = d.get("loop_config") or {}
        self.loop_layer_index_start = lc.get("core_start", d.get("loop_layer_index_start", 6))
        self.loop_layer_index_end = lc.get("core_end", d.get("loop_layer_index_end", 18))
        self.loop_num_passes = lc.get("num_passes", d.get("loop_num_passes", 3))

    @property
    def num_loop_layers(self) -> int:
        return self.loop_layer_index_end - self.loop_layer_index_start

    @property
    def num_instances(self) -> int:
        return self.num_hidden_layers + (self.loop_num_passes - 1) * self.num_loop_layers

    def is_full(self, li: int) -> bool:
        return self.layer_types[li] != "hybrid_sliding"

    def instance(self, li: int, pass_idx: int) -> int:
        """Indice della cache per (layer, passata), come `cache_offset` in transformers."""
        if pass_idx == 0:
            return li
        return self.num_hidden_layers + (pass_idx - 1) * self.num_loop_layers + li - self.loop_layer_index_start

    def schedule(self) -> list[tuple[int, int]]:
        """Sequenza (layer, passata) di un forward: 24 layer memorizzati -> 48 applicazioni."""
        ls, le = self.loop_layer_index_start, self.loop_layer_index_end
        out = [(li, 0) for li in range(le)]
        for p in range(1, self.loop_num_passes):
            out += [(li, p) for li in range(ls, le)]
        out += [(li, 0) for li in range(le, self.num_hidden_layers)]
        return out


# ----------------------------------------------------------------------------------------------------------------
# Primitive
# ----------------------------------------------------------------------------------------------------------------


def rms_norm(x, w, eps):
    xf = x.float()
    xf = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (w * xf).to(x.dtype)


def unweighted_rms(x, eps=1e-6):
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).to(x.dtype)


def l2_clip(x, thr):
    xf = x.float()
    n = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (thr / (n + 1e-6)).clamp(max=1.0)).to(x.dtype)


def scaled_l2_clip(x, scale, thr):
    xf = x.float() * scale.float()
    n = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (thr / (n + 1e-6)).clamp(max=1.0)).to(x.dtype)


def log_scale(x, pos, alpha, floor):
    tau = 1.0 + alpha * torch.log(((pos + 1).float() / floor).clamp(min=1.0))
    return (x.float() * tau.view(-1, *([1] * (x.dim() - 1)))).to(x.dtype)


def softcap(x, cap):
    return torch.tanh(x / cap) * cap


def linear(x, w):
    if isinstance(w, Q8):
        return w.apply(x)
    return F.linear(x.to(w.dtype), w)


def causal_conv(x, state, weight_lag):
    """Convoluzione causale per-canale con stato.

    x [T, C] fp32, state [K-1, C] fp32 (ultimi input, dal più vecchio), weight_lag [K, C] (lag 0 = token corrente).
    Aggiorna `state` in place e ritorna la somma pesata [T, C] (senza residuo).
    """
    K = weight_lag.shape[0]
    T = x.shape[0]
    ext = torch.cat([state, x], dim=0)  # [K-1+T, C]
    out = ext[K - 1 : K - 1 + T] * weight_lag[0]
    for lag in range(1, K):
        out = out + ext[K - 1 - lag : K - 1 - lag + T] * weight_lag[lag]
    state.copy_(ext[T:])
    return out


def dynamic_causal_conv(x, state, static_lag, dyn):
    """Come `causal_conv` ma con pesi per token: dyn [T, nh, K] condivisi nella testa, static_lag [K, C]."""
    K = static_lag.shape[0]
    T, C = x.shape
    nh = dyn.shape[1]
    ext = torch.cat([state, x], dim=0)
    out = torch.zeros(T, nh, C // nh, dtype=torch.float32, device=x.device)
    st = static_lag.view(K, nh, C // nh)
    for lag in range(K):
        w = st[lag].unsqueeze(0) + dyn[:, :, lag : lag + 1]  # [T, nh, hd]
        out = out + ext[K - 1 - lag : K - 1 - lag + T].view(T, nh, -1) * w
    state.copy_(ext[T:])
    return out.view(T, C)


def block_attention(blocks: list, partial, query):
    """Attention residual sui blocchi: query [nq, H] o [H] -> tupla di nq tensori [T, H] fp32."""
    stacked = torch.stack([*blocks, partial], dim=1).float()  # [T, B, H]
    stacked = unweighted_rms(stacked)
    H = stacked.shape[-1]
    q = query.float().view(-1, H)
    logits = torch.einsum("nh,tbh->tnb", q, stacked) * H**-0.5
    p = torch.softmax(logits, dim=-1)
    return torch.einsum("tnb,tbh->tnh", p, stacked).unbind(1)


def decode_attention_ref(q, K, V, kpos, qpos, rel, sinks, window, scale):
    """Stessa semantica del kernel CUDA `decode_attention` (1 query), in torch: specifica e fallback."""
    nh, hd = q.shape
    nkv = K.shape[0]
    g = nh // nkv
    Kf = K.float().repeat_interleave(g, 0)  # [nh, S, hd]
    Vf = V.float().repeat_interleave(g, 0)
    logits = torch.einsum("hd,hsd->hs", q.float() * scale, Kf)
    dist = qpos.view(1, 1) - kpos.view(1, -1)  # [1, S]
    valid = (kpos >= 0).view(1, -1) & (dist >= 0)
    if window:
        valid = valid & (dist < window)
    R = rel.shape[1]
    near = valid & (dist < R)
    logits = logits + torch.where(near, rel.float().gather(1, dist.clamp(0, R - 1).expand(nh, -1)), 0.0)
    logits = logits.masked_fill(~valid, float("-inf"))
    full = torch.cat([logits, sinks.float().view(nh, 1)], dim=1)
    p = torch.softmax(full, dim=-1)[:, :-1]
    return torch.einsum("hs,hsd->hd", p, Vf).to(q.dtype)


# ----------------------------------------------------------------------------------------------------------------
# Stato di una sequenza
# ----------------------------------------------------------------------------------------------------------------


@dataclass
class InstanceCache:
    sliding: bool
    k: torch.Tensor  # [nkv, S+1, hd], slot 0 = sink (zeri)
    v: torch.Tensor
    kpos: torch.Tensor  # [S+1] long: posizione per slot (SINK, EMPTY o >= 0)
    kconv: torch.Tensor  # [K-1, nkv*hd] fp32
    vconv: torch.Tensor
    aconv: torch.Tensor  # [K-1, H] fp32
    mconv: torch.Tensor


@dataclass
class Session:
    caches: list
    max_len: int
    pos: int = 0  # token già in cache
    meta: dict = field(default_factory=dict)

    def reset(self):
        for c in self.caches:
            c.k.zero_()
            c.v.zero_()
            c.kpos.fill_(EMPTY)
            c.kpos[0] = SINK
            for t in (c.kconv, c.vconv, c.aconv, c.mconv):
                t.zero_()
        self.pos = 0

    def nbytes(self) -> int:
        return sum(
            sum(t.numel() * t.element_size() for t in (c.k, c.v, c.kpos, c.kconv, c.vconv, c.aconv, c.mconv))
            for c in self.caches
        )


def session_bytes(cfg: TextConfig, max_len: int, dtype=torch.bfloat16) -> int:
    es = torch.tensor([], dtype=dtype).element_size()
    total = 0
    for li, p in cfg.schedule():
        full = cfg.is_full(li)
        nkv = cfg.num_key_value_heads if full else cfg.swa_num_key_value_heads
        hd = cfg.head_dim if full else cfg.swa_head_dim
        S = _round8((max_len if full else cfg.sliding_window_size) + 1)
        total += 2 * nkv * S * hd * es + S * 8 + 4 * (cfg.conv_kernel_size - 1) * (2 * nkv * hd + 2 * cfg.hidden_size)
    return total


# ----------------------------------------------------------------------------------------------------------------
# Modello
# ----------------------------------------------------------------------------------------------------------------


class InklingModel:
    """Parte densa del modello (tutto tranne gli esperti) + orchestrazione del loop."""

    FP32_KEYS = (
        "e_score_correction_bias",
        "mlp.gate.weight",
        "post_attention_convolution",
        "post_mlp_convolution",
        "sconv.conv1d",
        "attention_input",
        "mlp_input",
        "final_input",
        "message_input",
        "message_gate_proj",
        "forget_gate_proj",
    )

    def __init__(self, cfg: TextConfig, weights: dict, experts, device, dtype=torch.bfloat16, embed_device=None):
        self.cfg = cfg
        self.device = torch.device(device)
        self.dtype = dtype
        self.experts = experts
        self.eps = cfg.rms_norm_eps
        self.K = cfg.conv_kernel_size
        self.embed_device = torch.device(embed_device or device)
        self.decode_attn = None  # kernel CUDA opzionale (seppia_cuda.decode_attention)
        self.fused = None  # FusedDecoder: decode di un token con regioni fuse (vedi fused.py)
        self.w = {}
        known = ("layers.", "embed_tokens.", "norm.", "final_input.", "message_input.", "lm_head.")
        self.ignored = [n for n in weights if not n.startswith(known) and n != "experts.factors"]
        for name, t in weights.items():
            if name == "experts.factors" or name in self.ignored:
                continue
            if name == "embed_tokens.weight":
                self.w[name] = t.to(self.embed_device, dtype=dtype)
                continue
            keep32 = any(k in name for k in self.FP32_KEYS)
            self.w[name] = t.to(self.device, dtype=torch.float32 if keep32 else dtype)
        self._prep()

    # pesi derivati, precalcolati una volta
    def _prep(self):
        cfg = self.cfg
        for li in range(cfg.num_hidden_layers):
            p = f"layers.{li}."
            for conv in ("post_attention_convolution", "post_mlp_convolution"):
                w = self.w.pop(p + conv + ".conv1d.weight").float()  # [C, 1, K]
                self.w[p + conv + ".lag"] = w[:, 0, :].flip(-1).t().contiguous()  # [K, C], lag 0 = corrente
            for kv in ("k", "v"):
                base = p + f"self_attn.{kv}_proj.sconv."
                if cfg.is_full(li):
                    self.w[base + "static_lag"] = self.w.pop(base + "static_weight").float().contiguous()
                else:
                    w = self.w.pop(base + "conv1d.weight").float()
                    self.w[base + "lag"] = w[:, 0, :].flip(-1).t().contiguous()

    def W(self, name):
        return self.w[name]

    # ------------------------------------------------------------------------------------------------------------
    def new_session(self, max_len: int, device=None) -> Session:
        cfg, dev = self.cfg, torch.device(device or self.device)
        caches = []
        for i in range(cfg.num_instances):
            li = i if i < cfg.num_hidden_layers else cfg.loop_layer_index_start + (i - cfg.num_hidden_layers) % cfg.num_loop_layers
            full = cfg.is_full(li)
            nkv = cfg.num_key_value_heads if full else cfg.swa_num_key_value_heads
            hd = cfg.head_dim if full else cfg.swa_head_dim
            S = _round8((max_len if full else cfg.sliding_window_size) + 1)
            kpos = torch.full((S,), EMPTY, dtype=torch.long, device=dev)
            kpos[0] = SINK
            z = lambda *s: torch.zeros(*s, dtype=torch.float32, device=dev)  # noqa: E731
            caches.append(
                InstanceCache(
                    sliding=not full,
                    k=torch.zeros(nkv, S, hd, dtype=self.dtype, device=dev),
                    v=torch.zeros(nkv, S, hd, dtype=self.dtype, device=dev),
                    kpos=kpos,
                    kconv=z(self.K - 1, nkv * hd),
                    vconv=z(self.K - 1, nkv * hd),
                    aconv=z(self.K - 1, cfg.hidden_size),
                    mconv=z(self.K - 1, cfg.hidden_size),
                )
            )
        return Session(caches=caches, max_len=max_len)

    # ------------------------------------------------------------------------------------------------------------
    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        e = self.w["embed_tokens.weight"][ids.to(self.embed_device)].to(self.device)
        return rms_norm(e, self.w["embed_tokens.embed_norm.weight"], self.eps)

    def quantize_dense(self) -> int:
        """Pesi densi int8 (W8A16). Ritorna i byte di VRAM liberati."""
        saved = quantize_model_weights(self.w)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return saved

    def enable_fused(self) -> None:
        from .fused import FusedDecoder

        self.fused = FusedDecoder(self)

    def lm_head(self, h: torch.Tensor) -> torch.Tensor:
        if self.fused is not None and h.shape[0] == 1:
            return self.fused.lm_head(h)
        return softcap(linear(h, self.w["lm_head.weight"]).float(), self.cfg.final_logit_softcapping)

    def message_gate(self, p, h, msg):
        h, msg = h.float(), msg.float()
        g = torch.cat([unweighted_rms(h, self.eps), unweighted_rms(msg, self.eps)], dim=-1)
        g = linear(g, self.w[p + "down_proj.weight"]).float()
        f = torch.tanh(g @ self.w[p + "forget_gate_proj.weight"].t())
        m = torch.tanh(g @ self.w[p + "message_gate_proj.weight"].t())
        return (1 - f) * h + m * msg

    # ------------------------------------------------------------------------------------------------------------
    def _bias(self, cache: InstanceCache, kpos, qpos, rel, sinks, window, full_layout: bool):
        """Bias additivo [1, nh, T, S] (dtype del modello): maschera, bias relativo e sink."""
        T, nh, R = rel.shape
        S = kpos.shape[0]
        dist = qpos[:, None] - kpos[None, :]  # [T, S]
        invalid = (kpos[None, :] == EMPTY) | (dist < 0)
        if window is not None:
            invalid = invalid | (dist >= window)
        invalid = invalid & (kpos[None, :] != SINK)
        bias = torch.zeros(T, nh, S, dtype=torch.float32, device=rel.device)
        if full_layout:
            # chiavi in slot = posizione + 1: il bias relativo tocca solo le ultime R posizioni
            r = torch.arange(R, device=rel.device)
            slot = qpos[:, None] + 1 - r[None, :]  # [T, R]
            ok = (slot >= 1) & (slot < S)
            vals = torch.where(ok[:, None, :], rel.float(), 0.0)
            bias.scatter_add_(2, slot.clamp(0, S - 1)[:, None, :].expand(T, nh, R), vals)
        else:
            idx = dist.clamp(0, R - 1)[:, None, :].expand(T, nh, S)
            g = rel.float().gather(2, idx)
            okr = (dist >= 0) & (dist < R) & (kpos[None, :] >= 0)
            bias = torch.where(okr[:, None, :], g, bias)
        is_sink = (kpos == SINK)[None, None, :]
        bias = torch.where(is_sink, sinks.float()[:, :, None], bias)
        bias = bias.masked_fill(invalid[:, None, :], float("-inf"))
        return bias.permute(1, 0, 2).unsqueeze(0).to(self.dtype)

    def _sdpa(self, q, k, v, bias, scale):
        # q [T, nh, hd] -> [1, nh, T, hd]; k, v [nkv, S, hd] -> [1, nkv, S, hd]
        out = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), attn_mask=bias, scale=scale,
            enable_gqa=True,
        )
        return out[0].transpose(0, 1)  # [T, nh, hd]

    def attention(self, li, cache: InstanceCache, qh, kh, vh, qpos, kv_len=None, tile=None):
        """qh/kh/vh [T, H] (dtype). `qpos` [T] long sul device. Ritorna [T, H] (dtype)."""
        cfg, w = self.cfg, self.w
        p = f"layers.{li}.self_attn."
        full = cfg.is_full(li)
        nh = cfg.num_attention_heads if full else cfg.swa_num_attention_heads
        nkv = cfg.num_key_value_heads if full else cfg.swa_num_key_value_heads
        hd = cfg.head_dim if full else cfg.swa_head_dim
        T = qh.shape[0]

        q = linear(qh, w[p + "q_proj.linear.weight"]).view(T, nh, hd)
        if full:
            q = scaled_l2_clip(q, w[p + "q_proj.norm.scale"], cfg.qk_l2_clip_threshold)
            q = log_scale(q, qpos, cfg.log_scaling_alpha, cfg.log_scaling_n_floor)
        else:
            q = scaled_l2_clip(q, w[p + "q_proj.norm.scale"], cfg.qk_l2_clip_threshold)

        kv = []
        for name, hin, conv_state in (("k", kh, cache.kconv), ("v", vh, cache.vconv)):
            s = linear(hin, w[p + f"{name}_proj.linear.weight"])  # [T, nkv*hd]
            x = s.float()
            if full:
                dyn = linear(hin, w[p + f"{name}_proj.sconv.weight_proj.weight"]).float().view(T, nkv, self.K)
                y = dynamic_causal_conv(x, conv_state, w[p + f"{name}_proj.sconv.static_lag"], dyn)
                y = ((y + x) / math.sqrt(2 * self.K + 1)).to(s.dtype)
            else:
                y = causal_conv(x, conv_state, w[p + f"{name}_proj.sconv.lag"])
                y = ((y + x) / math.sqrt(self.K + 1)).to(s.dtype)
            y = y.view(T, nkv, hd)
            y = l2_clip(y, cfg.qk_l2_clip_threshold) if name == "k" else unweighted_rms(y, self.eps)
            kv.append(y)
        k_new, v_new = kv

        rs = linear(qh, w[p + "relative_position_bias.linear.weight"]).view(T, nh, cfg.d_rel)
        rs = scaled_l2_clip(rs, w[p + "relative_position_bias.norm.scale"], cfg.rel_l2_clip_threshold)
        if full:
            rs = log_scale(rs, qpos, cfg.log_scaling_alpha, cfg.log_scaling_n_floor)
        rel = rs @ w[p + "relative_position_bias.proj"].to(rs.dtype)  # [T, nh, R]
        sinks = linear(qh, w[p + "sink_proj.weight"])  # [T, nh]
        scale = hd**-0.5

        if full:
            slots = qpos + 1
            cache.k.index_copy_(1, slots, k_new.transpose(0, 1).to(cache.k.dtype))
            cache.v.index_copy_(1, slots, v_new.transpose(0, 1).to(cache.v.dtype))
            cache.kpos.index_copy_(0, slots, qpos)
            S = cache.k.shape[1] if kv_len is None else kv_len + 1
            K_, V_, kpos = cache.k[:, :S], cache.v[:, :S], cache.kpos[:S]
            window = None
        else:
            window = cfg.sliding_window_size
            if T == 1:
                # decode: si scrive prima (sovrascrive la posizione pos-W, fuori finestra) e si attende sul ring
                slot = 1 + qpos % window
                cache.k.index_copy_(1, slot, k_new.transpose(0, 1).to(cache.k.dtype))
                cache.v.index_copy_(1, slot, v_new.transpose(0, 1).to(cache.v.dtype))
                cache.kpos.index_copy_(0, slot, qpos)
                K_, V_, kpos = cache.k, cache.v, cache.kpos
            else:
                K_ = torch.cat([cache.k, k_new.transpose(0, 1).to(cache.k.dtype)], dim=1)
                V_ = torch.cat([cache.v, v_new.transpose(0, 1).to(cache.v.dtype)], dim=1)
                kpos = torch.cat([cache.kpos, qpos])

        if T == 1 and self.decode_attn is not None:
            o = self.decode_attn(
                q[0].contiguous(), K_, V_, kpos, qpos, rel[0].float().contiguous(),
                sinks[0].float().contiguous(), window or 0, scale,
            )[None]
        else:
            outs = []
            # ~64 MB per tensore temporaneo del bias: il prefill resta dentro la riserva di VRAM
            tile = tile or max(16, (64 << 20) // max(1, nh * K_.shape[1] * 4))
            for t0 in range(0, T, tile):
                sl = slice(t0, min(T, t0 + tile))
                bias = self._bias(cache, kpos, qpos[sl], rel[sl], sinks[sl], window, full_layout=full)
                outs.append(self._sdpa(q[sl], K_, V_, bias, scale))
            o = torch.cat(outs) if len(outs) > 1 else outs[0]

        if not full and T > 1:
            tail = slice(max(0, T - window), T)
            slot = 1 + qpos[tail] % window
            cache.k.index_copy_(1, slot, k_new[tail].transpose(0, 1).to(cache.k.dtype))
            cache.v.index_copy_(1, slot, v_new[tail].transpose(0, 1).to(cache.v.dtype))
            cache.kpos.index_copy_(0, slot, qpos[tail])

        o = o.reshape(T, nh * hd)
        gate = torch.sigmoid(linear(qh, w[p + "o_proj.gate_proj.weight"]).float())
        o = (o.float() * gate).to(self.dtype)
        return linear(o, w[p + "o_proj.linear.weight"])

    # ------------------------------------------------------------------------------------------------------------
    def router(self, li, x):
        if self.fused is not None and x.shape[0] == 1:
            return self.fused.route(li, x)
        cfg, p = self.cfg, f"layers.{li}.mlp.gate."
        logits = x.float() @ self.w[p + "weight"].t()
        scores = torch.sigmoid(logits)
        idx = torch.topk(scores + self.w[p + "e_score_correction_bias"], cfg.num_experts_per_tok, dim=-1, sorted=False).indices
        wts = scores.gather(1, idx)
        wts = wts / (wts.sum(-1, keepdim=True) + 1e-20) * cfg.route_scale
        return idx.int(), wts

    def short_conv(self, li, name, x, state):
        xf = x.float()
        y = causal_conv(xf, state, self.w[f"layers.{li}.{name}.lag"])
        return ((y + xf) / math.sqrt(self.K + 1)).to(x.dtype)

    def layer(self, li, cache, h, blocks, msgs, qpos, moe, kv_len=None):
        """Un decoder layer. `moe(li, x) -> y` esegue router + esperti."""
        if self.fused is not None and h.shape[0] == 1:
            return self.fused.layer(li, cache, h, blocks, msgs, qpos, moe, kv_len)
        cfg, w, eps = self.cfg, self.w, self.eps
        p = f"layers.{li}."
        dtype = h.dtype
        block_residual = h
        if not cfg.is_full(li):
            hs = block_attention(blocks, h, w[p + "attention_input.query"])[0] if li > 0 else h
            if msgs is None:
                qh = kh = vh = rms_norm(hs, w[p + "input_layernorm.weight"], eps).to(dtype)
            else:
                ln = w[p + "input_layernorm.weight"]
                qh = rms_norm(self.message_gate(p + "q_message_gate.", hs, msgs[:, 0]), ln, eps).to(dtype)
                kh = rms_norm(self.message_gate(p + "k_message_gate.", hs, msgs[:, 1]), ln, eps).to(dtype)
                vh = rms_norm(self.message_gate(p + "v_message_gate.", hs, msgs[:, 2]), ln, eps).to(dtype)
        else:
            if li == 0:
                qi = ki = vi = h
            else:
                qi, ki, vi = block_attention(blocks, h, w[p + "attention_input.query"])
            if msgs is not None:
                qi = self.message_gate(p + "q_message_gate.", qi, msgs[:, 0])
                ki = self.message_gate(p + "k_message_gate.", ki, msgs[:, 1])
                vi = self.message_gate(p + "v_message_gate.", vi, msgs[:, 2])
            qh = rms_norm(qi, w[p + "q_input_layernorm.weight"], eps).to(dtype)
            kh = rms_norm(ki, w[p + "k_input_layernorm.weight"], eps).to(dtype)
            vh = rms_norm(vi, w[p + "v_input_layernorm.weight"], eps).to(dtype)

        a = self.attention(li, cache, qh, kh, vh, qpos, kv_len=kv_len)
        a = self.short_conv(li, "post_attention_convolution", a, cache.aconv)

        residual = hs2 = a.float()
        if li % cfg.n_layers_per_attn_res_block == 0:
            blocks = [*blocks, block_residual]
        else:
            residual = hs2 = block_residual.float() + hs2
        m = block_attention(blocks, hs2, w[p + "mlp_input.query"])[0]
        if msgs is not None:
            m = self.message_gate(p + "mlp_message_gate.", m, msgs[:, 3])
        m = rms_norm(m, w[p + "post_attention_layernorm.weight"], eps).to(dtype)
        m = moe(li, m)
        m = self.short_conv(li, "post_mlp_convolution", m, cache.mconv)
        return (residual + m.float()).to(dtype)

    def message_source(self, prev_blocks, prev_h):
        """Blocchi della passata precedente da cui si leggono i messaggi: [T, B, H] fp32."""
        if self.fused is not None and prev_h.shape[0] == 1:
            return self.fused.message_source(prev_blocks, prev_h)
        return unweighted_rms(torch.stack([*prev_blocks, prev_h], dim=1).float())

    def message(self, source, j):
        """Messaggi del layer `j` del loop: [T, 4, H] fp32.

        Si calcolano un layer alla volta: tutti insieme sarebbero [nloop, T, 4, H], circa 0,9 GB con 2048 token.
        """
        if self.fused is not None and source.shape[0] == 1:
            return self.fused.message_for(source, j)
        q = self.w["message_input.query"][j].float()  # [4, H]
        logits = torch.einsum("nh,tbh->tnb", q, source) * source.shape[-1] ** -0.5
        return torch.einsum("tnb,tbh->tnh", torch.softmax(logits, dim=-1), source)

    def default_moe(self, li, x):
        idx, wts = self.router(li, x)
        return self.experts.run(li, x, idx, wts)

    # ------------------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def forward(self, session: Session, x: torch.Tensor, qpos: torch.Tensor, moe=None, kv_len=None):
        """x [T, H] embedding normalizzati; qpos [T] posizioni. Ritorna l'hidden finale normalizzato [T, H]."""
        cfg = self.cfg
        moe = moe or self.default_moe
        ls, le, nb = cfg.loop_layer_index_start, cfg.loop_layer_index_end, cfg.n_layers_per_attn_res_block
        C = session.caches

        def run(li, inst, h, blocks, msgs):
            new = self.layer(li, C[inst], h, blocks, msgs, qpos, moe, kv_len=kv_len)
            if li % nb == 0:
                blocks = [*blocks, h]
            return new, blocks

        h, blocks = x, []
        for li in range(ls):
            h, blocks = run(li, li, h, blocks, None)
        pre_h, pre_blocks = h, blocks
        for li in range(ls, le):
            h, blocks = run(li, li, h, blocks, None)
        source = None
        for p in range(1, cfg.loop_num_passes):
            source = None  # libera la sorgente della passata precedente prima di allocare la nuova
            source = self.message_source(blocks[len(pre_blocks) + 1 :], h)
            h, blocks = pre_h, pre_blocks
            for j, li in enumerate(range(ls, le)):
                h, blocks = run(li, cfg.instance(li, p), h, blocks, self.message(source, j))
        for li in range(le, cfg.num_hidden_layers):
            h, blocks = run(li, li, h, blocks, None)
        if self.fused is not None and h.shape[0] == 1:
            return self.fused.finish(blocks, h)
        h = block_attention(blocks, h, self.w["final_input.query"])[0]
        return rms_norm(h, self.w["norm.weight"], self.eps).to(self.dtype)
