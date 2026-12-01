"""Decode di un token con regioni fuse da `torch.compile`.

Il decode non è limitato dalla banda ma dal numero di kernel: ogni token lancia circa 11.800 kernel, il 96% sotto i
6 microsecondi, quasi tutti operazioni elementari di PyTorch (normalizzazioni, convoluzioni, attention residuals).
Qui le stesse operazioni sono raccolte in poche funzioni pure che Inductor fonde in pochi kernel.

Per layer, il percorso è
    pre -> front -> [scritture in cache + kernel decode_attn] -> back -> [router + esperti] -> post
Le funzioni compilate sono pure (nessuna scrittura in place): stati delle convoluzioni e cache si aggiornano fuori,
con poche copie. Valgono solo per T=1; il prefill resta com'è. La semantica è quella di `InklingModel.layer`.
"""

from __future__ import annotations

import math
import os
import warnings

import torch

from .model import (
    block_attention, l2_clip, linear, log_scale, rms_norm, scaled_l2_clip, softcap, unweighted_rms,
)
from .w8 import Q8

# la compilazione richiede minuti: la cache evita di rifarla a ogni avvio (e sopravvive a /tmp svuotato)
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(os.path.expanduser("~"), ".cache", "seppia", "inductor"))


# Ogni funzione compilata ha una variante per forma e lista di blocchi (lunghezze diverse nei vari layer): il limite
# predefinito (8) è troppo basso e le varianti in più girerebbero senza fusione, in silenzio.
torch._dynamo.config.cache_size_limit = 64
torch._dynamo.config.accumulated_cache_size_limit = 1024


def _compile(fn):
    return torch.compile(fn, dynamic=False)


# ----------------------------------------------------------------------------------------------------------------
# Funzioni pure (compilate)
# ----------------------------------------------------------------------------------------------------------------


def lin(x, w):
    """Prodotto con un peso bf16 o int8 (tupla (q, scala): le funzioni compilate non ricevono oggetti Python)."""
    if isinstance(w, tuple):
        return torch.ops.seppia.w8_linear(x.to(torch.bfloat16).contiguous(), w[0], w[1])
    return linear(x, w)


def conv_pure(x, state, w):
    """Come `causal_conv`, ma ritorna il nuovo stato invece di scriverlo. x [T, C] fp32, state [K-1, C], w [K, C]."""
    K, T = w.shape[0], x.shape[0]
    ext = torch.cat([state, x], dim=0)
    out = ext[K - 1 : K - 1 + T] * w[0]
    for lag in range(1, K):
        out = out + ext[K - 1 - lag : K - 1 - lag + T] * w[lag]
    return out, ext[T:]


def dyn_conv_pure(x, state, static_lag, dyn):
    K = static_lag.shape[0]
    T, C = x.shape
    nh = dyn.shape[1]
    ext = torch.cat([state, x], dim=0)
    out = torch.zeros(T, nh, C // nh, dtype=torch.float32, device=x.device)
    st = static_lag.view(K, nh, C // nh)
    for lag in range(K):
        w = st[lag].unsqueeze(0) + dyn[:, :, lag : lag + 1]
        out = out + ext[K - 1 - lag : K - 1 - lag + T].view(T, nh, -1) * w
    return out.view(T, C), ext[T:]


def short_conv_pure(x, state, lag):
    K = lag.shape[0]
    xf = x.float()
    y, new = conv_pure(xf, state, lag)
    return ((y + xf) / math.sqrt(K + 1)).to(x.dtype), new


def message_gate(h, msg, gate, eps):
    down, forget, gain = gate
    h, msg = h.float(), msg.float()
    g = torch.cat([unweighted_rms(h, eps), unweighted_rms(msg, eps)], dim=-1)
    g = linear(g, down).float()
    f = torch.tanh(g @ forget.t())
    m = torch.tanh(g @ gain.t())
    return (1 - f) * h + m * msg


def pre_fn(full, first, h, blocks, att_q, lns, gates, msgs, eps):
    """Ingressi normalizzati di q, k, v del layer."""
    dtype = h.dtype
    if not full:
        hs = h if first else block_attention(blocks, h, att_q)[0]
        if gates is None:
            qh = kh = vh = rms_norm(hs, lns[0], eps).to(dtype)
        else:
            qh, kh, vh = (rms_norm(message_gate(hs, msgs[:, i], gates[i], eps), lns[0], eps).to(dtype) for i in range(3))
        return qh, kh, vh
    if first:
        qi = ki = vi = h
    else:
        qi, ki, vi = block_attention(blocks, h, att_q)
    if gates is not None:
        qi, ki, vi = (message_gate(x, msgs[:, i], gates[i], eps) for i, x in enumerate((qi, ki, vi)))
    return (rms_norm(qi, lns[0], eps).to(dtype), rms_norm(ki, lns[1], eps).to(dtype),
            rms_norm(vi, lns[2], eps).to(dtype))


def front_fn(full, qh, kh, vh, qpos, kconv, vconv, w, c):
    """Proiezioni, convoluzioni e bias relativo. Ritorna q, k, v nuovi, rel, sinks e i nuovi stati delle convoluzioni."""
    (q_w, q_scale, k_w, v_w, k_conv, v_conv, k_dyn, v_dyn, rel_w, rel_scale, rel_proj, sink_w) = w
    nh, nkv, hd, d_rel, qk_clip, rel_clip, alpha, floor, eps = c
    T = qh.shape[0]
    q = scaled_l2_clip(lin(qh, q_w).view(T, nh, hd), q_scale, qk_clip)
    if full:
        q = log_scale(q, qpos, alpha, floor)
    out = []
    for hin, w_lin, conv, dyn_w, state, is_k in ((kh, k_w, k_conv, k_dyn, kconv, True), (vh, v_w, v_conv, v_dyn, vconv, False)):
        s = lin(hin, w_lin)
        x = s.float()
        if full:
            dyn = linear(hin, dyn_w).float().view(T, nkv, conv.shape[0])
            y, new = dyn_conv_pure(x, state, conv, dyn)
            y = ((y + x) / math.sqrt(2 * conv.shape[0] + 1)).to(s.dtype)
        else:
            y, new = conv_pure(x, state, conv)
            y = ((y + x) / math.sqrt(conv.shape[0] + 1)).to(s.dtype)
        y = y.view(T, nkv, hd)
        y = l2_clip(y, qk_clip) if is_k else unweighted_rms(y, eps)
        out.append((y, new))
    rs = scaled_l2_clip(linear(qh, rel_w).view(T, nh, d_rel), rel_scale, rel_clip)
    if full:
        rs = log_scale(rs, qpos, alpha, floor)
    rel = rs @ rel_proj.to(rs.dtype)
    sinks = linear(qh, sink_w)
    return q, out[0][0], out[1][0], rel, sinks, out[0][1], out[1][1]


def back_fn(append, o, qh, block_residual, blocks, msgs, aconv, w, eps):
    """Dopo l'attention: gate, proiezione di uscita, convoluzione, residuo e ingresso del MoE."""
    gate_w, o_w, aconv_lag, mlp_q, mlp_gate, post_ln = w
    dtype = qh.dtype
    o = o.reshape(qh.shape[0], -1)
    gate = torch.sigmoid(lin(qh, gate_w).float())
    a = lin((o.float() * gate).to(dtype), o_w)
    a, new_aconv = short_conv_pure(a, aconv, aconv_lag)
    hs2 = a.float() if append else block_residual.float() + a.float()
    m = block_attention(blocks, hs2, mlp_q)[0]
    if mlp_gate is not None:
        m = message_gate(m, msgs[:, 3], mlp_gate, eps)
    return rms_norm(m, post_ln, eps).to(dtype), hs2, new_aconv


def post_fn(m, residual, mconv, lag):
    m, new = short_conv_pure(m, mconv, lag)
    return (residual + m.float()).to(m.dtype), new


def router_fn(x, gate_w, bias, k, route_scale):
    scores = torch.sigmoid(x.float() @ gate_w.t())
    idx = torch.topk(scores + bias, k, dim=-1, sorted=False).indices
    wts = scores.gather(1, idx)
    return idx.int(), wts / (wts.sum(-1, keepdim=True) + 1e-20) * route_scale


def source_fn(blocks, h):
    return unweighted_rms(torch.stack([*blocks, h], dim=1).float())


def message_fn(q, source):
    logits = torch.einsum("nh,tbh->tnb", q.float(), source) * source.shape[-1] ** -0.5
    return torch.einsum("tnb,tbh->tnh", torch.softmax(logits, dim=-1), source)


def final_fn(blocks, h, query, norm_w, eps):
    return rms_norm(block_attention(blocks, h, query)[0], norm_w, eps)


def head_fn(h, w, cap):
    return softcap(lin(h, w).float(), cap)


# ----------------------------------------------------------------------------------------------------------------


class FusedDecoder:
    """Esegue il decode di un token di `InklingModel` con le funzioni qui sopra."""

    def __init__(self, model):
        self.m = model
        cfg = model.cfg
        w = {k: ((v.q, v.scale) if isinstance(v, Q8) else v) for k, v in model.w.items()}
        self.w = w
        self.eps = model.eps
        names = ("pre", "front", "back", "post", "router", "source", "message", "final", "head")
        fns = (pre_fn, front_fn, back_fn, post_fn, router_fn, source_fn, message_fn, final_fn, head_fn)
        for n, f in zip(names, fns):
            setattr(self, n, _compile(f))
        self.lw = []
        for li in range(cfg.num_hidden_layers):
            p, a = f"layers.{li}.", f"layers.{li}.self_attn."
            full = cfg.is_full(li)
            gates = lambda g: tuple(w[p + g + f"_message_gate.{k}.weight"] for k in ("down_proj", "forget_gate_proj", "message_gate_proj")) if p + g + "_message_gate.down_proj.weight" in w else None  # noqa: E731
            in_gates = None if gates("q") is None else (gates("q"), gates("k"), gates("v"))
            lns = (w[p + "q_input_layernorm.weight"], w[p + "k_input_layernorm.weight"], w[p + "v_input_layernorm.weight"]) \
                if full else (w[p + "input_layernorm.weight"],)
            conv = lambda kv: w[a + f"{kv}_proj.sconv." + ("static_lag" if full else "lag")]  # noqa: E731
            dyn = lambda kv: w[a + f"{kv}_proj.sconv.weight_proj.weight"] if full else None  # noqa: E731
            front_w = (w[a + "q_proj.linear.weight"], w[a + "q_proj.norm.scale"], w[a + "k_proj.linear.weight"],
                       w[a + "v_proj.linear.weight"], conv("k"), conv("v"), dyn("k"), dyn("v"),
                       w[a + "relative_position_bias.linear.weight"], w[a + "relative_position_bias.norm.scale"],
                       w[a + "relative_position_bias.proj"], w[a + "sink_proj.weight"])
            back_w = (w[a + "o_proj.gate_proj.weight"], w[a + "o_proj.linear.weight"],
                      w[p + "post_attention_convolution.lag"], w[p + "mlp_input.query"], gates("mlp"),
                      w[p + "post_attention_layernorm.weight"])
            self.lw.append({
                "full": full, "att_q": w.get(p + "attention_input.query"), "lns": lns, "in_gates": in_gates,
                "front_w": front_w, "back_w": back_w, "back_w_plain": back_w[:4] + (None,) + back_w[5:],
                "mconv": w[p + "post_mlp_convolution.lag"],
                "router": (w[p + "mlp.gate.weight"], w[p + "mlp.gate.e_score_correction_bias"]),
                "consts": (cfg.num_attention_heads if full else cfg.swa_num_attention_heads,
                           cfg.num_key_value_heads if full else cfg.swa_num_key_value_heads,
                           cfg.head_dim if full else cfg.swa_head_dim, cfg.d_rel, cfg.qk_l2_clip_threshold,
                           cfg.rel_l2_clip_threshold, cfg.log_scaling_alpha, cfg.log_scaling_n_floor, model.eps),
            })

    # -- un layer -----------------------------------------------------------------------------------------------
    def layer(self, li, cache, h, blocks, msgs, qpos, moe, kv_len=None):
        m, cfg, L = self.m, self.m.cfg, self.lw[li]
        full = L["full"]
        block_residual = h
        qh, kh, vh = self.pre(full, li == 0, h, blocks, L["att_q"], L["lns"], L["in_gates"] if msgs is not None else None,
                              msgs, self.eps)
        q, k_new, v_new, rel, sinks, kc, vc = self.front(full, qh, kh, vh, qpos, cache.kconv, cache.vconv,
                                                         L["front_w"], L["consts"])
        cache.kconv.copy_(kc)
        cache.vconv.copy_(vc)
        if full:
            slots = qpos + 1
            window = None
        else:
            window = cfg.sliding_window_size
            slots = 1 + qpos % window
        cache.k.index_copy_(1, slots, k_new.transpose(0, 1).to(cache.k.dtype))
        cache.v.index_copy_(1, slots, v_new.transpose(0, 1).to(cache.v.dtype))
        cache.kpos.index_copy_(0, slots, qpos)
        if full:
            S = cache.k.shape[1] if kv_len is None else kv_len + 1
            K_, V_, kpos = cache.k[:, :S], cache.v[:, :S], cache.kpos[:S]
        else:
            K_, V_, kpos = cache.k, cache.v, cache.kpos
        hd = L["consts"][2]
        o = m.decode_attn(q[0].contiguous(), K_, V_, kpos, qpos, rel[0].float().contiguous(),
                          sinks[0].float().contiguous(), window or 0, hd**-0.5)[None]
        append = li % cfg.n_layers_per_attn_res_block == 0
        blocks2 = [*blocks, block_residual] if append else blocks
        mm, residual, new_a = self.back(append, o, qh, block_residual, blocks2, msgs, cache.aconv,
                                                 L["back_w"] if msgs is not None else L["back_w_plain"], self.eps)
        cache.aconv.copy_(new_a)
        y = moe(li, mm)
        out, new_m = self.post(y, residual, cache.mconv, L["mconv"])
        cache.mconv.copy_(new_m)
        return out

    # -- il resto del forward -----------------------------------------------------------------------------------
    def route(self, li, x):
        gate_w, bias = self.lw[li]["router"]
        return self.router(x, gate_w, bias, self.m.cfg.num_experts_per_tok, self.m.cfg.route_scale)

    def message_source(self, prev_blocks, prev_h):
        return self.source(list(prev_blocks), prev_h)

    def message_for(self, source, j):
        return self.message(self.m.w["message_input.query"][j], source)

    def finish(self, blocks, h):
        return self.final(blocks, h, self.m.w["final_input.query"], self.m.w["norm.weight"], self.eps).to(self.m.dtype)

    def lm_head(self, h):
        return self.head(h, self.w["lm_head.weight"], self.m.cfg.final_logit_softcapping)


def warm_up(model, device) -> None:
    """Compila ogni variante su una sessione minuscola, prima che esista una conversazione da proteggere."""
    s = model.new_session(max_len=16)
    zero_moe = lambda li, x: torch.zeros_like(x)  # noqa: E731
    with torch.no_grad():
        for pos in range(2):
            x = model.embed(torch.tensor([1]))
            qpos = torch.tensor([pos], device=device)
            h = model.forward(s, x, qpos, moe=zero_moe, kv_len=pos + 1)
            model.lm_head(h)
            model.router(0, h)
    torch.cuda.synchronize()
    del s
    torch.cuda.empty_cache()
