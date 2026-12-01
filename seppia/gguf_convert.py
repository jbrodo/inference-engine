"""Conversione di un GGUF di Inkling 2 Mini (llama.cpp) nel formato Seppia.

Legge il file con la libreria `gguf`, riporta i tensori ai nomi e ai layout di Seppia (gli stessi del checkpoint
originale convertito da `seppia convert`) e scrive `dense.safetensors`, `experts.bin` e `seppia.json`.

Per ora gli esperti, qualunque sia il loro formato nel GGUF (NVFP4, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ4_NL...), vengono
decodificati in float e ricodificati in NVFP4: è la strada che permette di verificare tutta la mappa dei tensori su
qualunque GGUF di Inkling 2, ma NON dà il vantaggio di memoria del GGUF (gli esperti ricodificati pesano 4,5 bit per
peso) e aggiunge l'errore della ricodifica. Il vantaggio arriva con i kernel nativi per i formati del GGUF.

Il tokenizer non si ricostruisce dal GGUF: serve la cartella del modello originale (`--tokenizer-dir`).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from safetensors.torch import save_file

from .convert import TOKENIZER_FILES
from .formats import NVFP4, ExpertLayout, pack_record, quantize_nvfp4

ARCH = "inkling2_loop"

# nome GGUF (senza "blk.N.") -> nome Seppia (senza "layers.N."), più la trasformazione del layout
_LAYER_TENSORS = {
    "attn_q.weight": "self_attn.q_proj.linear.weight",
    "attn_k.weight": "self_attn.k_proj.linear.weight",
    "attn_v.weight": "self_attn.v_proj.linear.weight",
    "attn_output.weight": "self_attn.o_proj.linear.weight",
    "attn_gate.weight": "self_attn.o_proj.gate_proj.weight",
    "attn_rel.weight": "self_attn.relative_position_bias.linear.weight",
    "attn_sink_proj.weight": "self_attn.sink_proj.weight",
    "attn_q_clip.weight": "self_attn.q_proj.norm.scale",
    "attn_rel_clip.weight": "self_attn.relative_position_bias.norm.scale",
    "attn_k_conv_proj.weight": "self_attn.k_proj.sconv.weight_proj.weight",
    "attn_v_conv_proj.weight": "self_attn.v_proj.sconv.weight_proj.weight",
    "attn_norm.weight": "input_layernorm.weight",
    "attn_q_inp_norm.weight": "q_input_layernorm.weight",
    "attn_k_inp_norm.weight": "k_input_layernorm.weight",
    "attn_v_inp_norm.weight": "v_input_layernorm.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "attn_res_query.weight": "attention_input.query",
    "ffn_res_query.weight": "mlp_input.query",
    "ffn_gate_inp.weight": "mlp.gate.weight",
    "exp_probs_b.bias": "mlp.gate.e_score_correction_bias",
}
for _g, _h in (("q", "q"), ("k", "k"), ("v", "v"), ("ffn", "mlp")):
    for _a, _b in (("down", "down_proj"), ("forget", "forget_gate_proj"), ("gain", "message_gate_proj")):
        _LAYER_TENSORS[f"loop_{_g}_ctrl_{_a}.weight"] = f"{_h}_message_gate.{_b}.weight"

_GLOBAL_TENSORS = {
    "token_embd.weight": "embed_tokens.weight",
    "token_embd_norm.weight": "embed_tokens.embed_norm.weight",
    "output.weight": "lm_head.weight",
    "output_norm.weight": "norm.weight",
    "output_res_query.weight": "final_input.query",
}


def _gguf():
    try:
        import gguf
    except ImportError:
        raise SystemExit("serve il pacchetto `gguf` per leggere i file GGUF: pip install gguf") from None
    return gguf


def read_tensor(rt) -> torch.Tensor:
    """Tensore del GGUF decodificato in float32, con le dimensioni nell'ordine di numpy (ultima = più veloce)."""
    from gguf.quants import dequantize

    return torch.from_numpy(np.array(dequantize(rt.data, rt.tensor_type)))  # copia: il file è mappato in sola lettura


def text_config(reader) -> dict:
    """Configurazione del testo (nomi di Seppia/transformers) dai metadati del GGUF."""

    def get(key, default=None):
        f = reader.fields.get(key)
        return default if f is None else f.contents()

    arch = get("general.architecture")
    if arch != ARCH:
        raise SystemExit(f"architettura '{arch}' non supportata: serve '{ARCH}' (Inkling 2 Mini)")
    p = ARCH + "."
    sliding = list(get(p + "attention.sliding_window_pattern"))
    heads, kv = list(get(p + "attention.head_count")), list(get(p + "attention.head_count_kv"))
    full_i = sliding.index(False)
    swa_i = sliding.index(True)
    return dict(
        model_type="inkling2_loop_text",
        hidden_size=get(p + "embedding_length"),
        num_hidden_layers=get(p + "block_count"),
        num_attention_heads=heads[full_i], num_key_value_heads=kv[full_i], head_dim=get(p + "attention.key_length"),
        swa_num_attention_heads=heads[swa_i], swa_num_key_value_heads=kv[swa_i],
        swa_head_dim=get(p + "attention.key_length_swa"),
        sliding_window_size=get(p + "attention.sliding_window"),
        rel_extent=get(p + "attention.relative_extent"), d_rel=get(p + "attention.relative_length"),
        moe_intermediate_size=get(p + "expert_feed_forward_length"), n_routed_experts=get(p + "expert_count"),
        num_experts_per_tok=get(p + "expert_used_count"),
        loop_config=dict(core_start=get(p + "loop.start"), core_end=get(p + "loop.end"),
                         num_passes=get(p + "loop.count"), gate_rank=get(p + "loop.gate_rank"), is_varloop=False),
        loop_gate_rank=get(p + "loop.gate_rank"),
        log_scaling_n_floor=int(get(p + "attention.log_scale_floor")),
        log_scaling_alpha=get(p + "attention.log_scale_alpha"),
        vocab_size=get(p + "vocab_size"), unpadded_vocab_size=get(p + "vocab_size_unpadded"),
        eos_token_id=get("tokenizer.ggml.eos_token_id"), conv_kernel_size=get(p + "shortconv.l_cache"),
        rms_norm_eps=get(p + "attention.layer_norm_rms_epsilon"),
        qk_l2_clip_threshold=get(p + "attention.qk_clip"), rel_l2_clip_threshold=get(p + "attention.relative_clip"),
        final_logit_softcapping=get(p + "final_logit_softcapping"),
        n_layers_per_attn_res_block=get(p + "attn_res.block_size"), route_scale=get(p + "expert_weights_scale"),
        mlp_gate_softcap=get(p + "activation.situ_beta"), mlp_up_softcap=get(p + "activation.situ_linear_beta"),
        layer_types=["hybrid_sliding" if s else "hybrid" for s in sliding],
    )


def conv_weights(x: torch.Tensor, sliding: bool, post: bool, name: str) -> tuple[str, torch.Tensor]:
    """Convoluzione corta: nel GGUF [canali, K] con le prese in ordine temporale; in Seppia dipende dal layer."""
    if sliding or post:
        return name + ".conv1d.weight", x.unsqueeze(1)  # [C, 1, K]
    return name + ".static_weight", x.T.flip(0).contiguous()  # [K, C] in ordine di lag (vedi il convertitore di llama.cpp)


def convert_dense(reader, cfg: dict, verbose: bool = True, kinds: dict | None = None) -> dict[str, torch.Tensor]:
    """Tensori non esperti. Se `kinds` è un dict, vi si scrive il tipo GGUF di ciascun tensore (nome Seppia -> tipo)."""
    L, ls, le = cfg["num_hidden_layers"], cfg["loop_config"]["core_start"], cfg["loop_config"]["core_end"]
    sliding = [t == "hybrid_sliding" for t in cfg["layer_types"]]
    out: dict[str, torch.Tensor] = {}
    msg: dict[int, torch.Tensor] = {}
    unknown = []

    qtype = ""

    def put(name: str, t: torch.Tensor, keep_f32: bool) -> None:
        out[name] = t.float() if keep_f32 else t.to(torch.bfloat16)
        if kinds is not None:
            kinds[name] = qtype

    for rt in reader.tensors:
        n = rt.name
        if "_exps." in n:
            continue
        qtype = rt.tensor_type.name
        f32 = rt.tensor_type.name == "F32"
        m = re.match(r"blk\.(\d+)\.(.+)$", n)
        if m is None:
            if n in _GLOBAL_TENSORS:
                t = read_tensor(rt)
                if n == "output.weight":
                    t = t[: cfg["unpadded_vocab_size"]]
                put(_GLOBAL_TENSORS[n], t, f32)
            else:
                unknown.append(n)
            continue
        li, rest = int(m.group(1)), m.group(2)
        p = f"layers.{li}."
        t = read_tensor(rt)
        if rest in _LAYER_TENSORS:
            put(p + _LAYER_TENSORS[rest], t, f32)
        elif rest in ("attn_k_conv.weight", "attn_v_conv.weight"):
            name, w = conv_weights(t, sliding[li], False, p + f"self_attn.{rest[5]}_proj.sconv")
            put(name, w, f32)
        elif rest in ("attn_post_conv.weight", "ffn_post_conv.weight"):
            name, w = conv_weights(t, True, True, p + ("post_attention_convolution" if rest.startswith("attn") else "post_mlp_convolution"))
            put(name, w, f32)
        elif rest == "attn_rel_bias.weight":
            put(p + "self_attn.relative_position_bias.proj", t.T.contiguous(), f32)
        elif rest == "loop_msg_query.weight":
            msg[li] = t
        else:
            unknown.append(n)
    if unknown:
        raise SystemExit(f"tensori del GGUF senza corrispondenza: {unknown[:6]}{' ...' if len(unknown) > 6 else ''}")
    if sorted(msg) != list(range(ls, le)):
        raise SystemExit(f"loop_msg_query presente per i layer {sorted(msg)}, attesi {ls}-{le - 1}")
    out["message_input.query"] = torch.stack([msg[i] for i in range(ls, le)]).float()
    if kinds is not None:
        kinds["message_input.query"] = "F32"
    return out


def expert_matrices(by_name: dict, li: int, e: int, H: int, I: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(gate_up [2I, H] con le righe interlacciate come in Seppia, down [H, I]) di un esperto, in float32.

    Include il fattore per esperto `.scale` dove c'è (nel GGUF è separato dai pesi e si applica dopo il prodotto)."""
    from gguf.quants import dequantize

    out = []
    for tag, key in (("gu", "ffn_gate_up_exps"), ("dn", "ffn_down_exps")):
        rt = by_name[f"blk.{li}.{key}.weight"]
        w = torch.from_numpy(np.array(dequantize(rt.data[e], rt.tensor_type)))
        sc = by_name.get(f"blk.{li}.{key}.scale")
        if sc is not None:
            w = w * float(np.asarray(sc.data).reshape(-1)[e])
        if tag == "gu":  # GGUF: [gate (I righe); up (I righe)] -> Seppia: righe interlacciate gate, up, gate, up...
            w = torch.stack([w[:I], w[I:]], dim=1).reshape(2 * I, H)
        out.append(w)
    return out[0], out[1]


def convert_experts(reader, cfg: dict, out_dir: str, workers: int = 8, verbose: bool = True):
    """Esperti -> NVFP4 di Seppia. Ritorna (meta dei layer, fattori [L, E, 2])."""
    L, E = cfg["num_hidden_layers"], cfg["n_routed_experts"]
    H, I = cfg["hidden_size"], cfg["moe_intermediate_size"]
    by_name = {t.name: t for t in reader.tensors}
    layout = ExpertLayout(NVFP4, H, I)
    layout.check()
    factors = torch.ones(L, E, 2)
    meta, offset = [], 0

    def one(li: int, e: int):
        parts, fac = {}, []
        for tag, w in zip(("gu", "dn"), expert_matrices(by_name, li, e, H, I)):
            packed, scale, factor = quantize_nvfp4(w)
            parts[f"{tag}_w"], parts[f"{tag}_s"] = packed, scale
            fac.append(factor)
        return pack_record(layout, parts), fac

    with open(os.path.join(out_dir, "experts.bin"), "wb") as f, ThreadPoolExecutor(workers) as pool:
        for li in range(L):
            t0 = time.time()
            results = list(pool.map(lambda e: one(li, e), range(E)))
            recs = torch.stack([r for r, _ in results])
            factors[li] = torch.tensor([fac for _, fac in results], dtype=torch.float32)
            f.write(recs.numpy().tobytes())
            meta.append({"fmt": NVFP4, "offset": offset, "record_bytes": layout.record_bytes})
            offset += recs.numel()
            if verbose:
                kinds = "/".join(sorted({by_name[f"blk.{li}.ffn_{k}_exps.weight"].tensor_type.name for k in ("gate_up", "down")}))
                print(f"  layer {li:2d}: {kinds} -> NVFP4 ({time.time() - t0:.0f}s)", flush=True)
    return meta, factors


def convert_gguf(gguf_path: str, out_dir: str, tokenizer_dir: str, verbose: bool = True) -> None:
    t0 = time.time()
    gguf = _gguf()
    for name in ("tokenizer.json", "tokenizer_config.json"):
        if not os.path.exists(os.path.join(tokenizer_dir, name)):
            raise SystemExit(f"{name} non trovato in {tokenizer_dir}: serve la cartella del modello originale")
    reader = gguf.GGUFReader(gguf_path)
    cfg = text_config(reader)
    os.makedirs(out_dir, exist_ok=True)
    if verbose:
        print(f"{os.path.basename(gguf_path)}: {len(reader.tensors)} tensori, {cfg['num_hidden_layers']} layer")
    dense = convert_dense(reader, cfg, verbose)
    meta_layers, factors = convert_experts(reader, cfg, out_dir, verbose=verbose)
    dense["experts.factors"] = factors
    save_file(dense, os.path.join(out_dir, "dense.safetensors"))
    meta = {"format_version": 1, "text_config": cfg,
            "experts": {"hidden": cfg["hidden_size"], "inter": cfg["moe_intermediate_size"],
                        "num_experts": cfg["n_routed_experts"], "layers": meta_layers, "file": "experts.bin"},
            "source": {"gguf": os.path.basename(gguf_path)}}
    with open(os.path.join(out_dir, "seppia.json"), "w") as f:
        json.dump(meta, f, indent=1)
    for name in TOKENIZER_FILES:
        src = os.path.join(tokenizer_dir, name)
        if os.path.exists(src) and name != "config.json":
            shutil.copy(src, os.path.join(out_dir, name))
    if verbose:
        print(f"fatto in {time.time() - t0:.0f}s -> {out_dir}")
