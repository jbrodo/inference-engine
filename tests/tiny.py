"""Modello Inkling 2 Mini in miniatura (stessa architettura, dimensioni minuscole) per i test."""

import os

import torch
from safetensors.torch import load_file, save_file

from seppia.formats import quantize_mxfp8, quantize_nvfp4

TEXT = dict(
    hidden_size=64, num_hidden_layers=18, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16, sliding_window_size=8, rel_extent=8,
    d_rel=4, moe_intermediate_size=32, n_routed_experts=8, num_experts_per_tok=2, loop_layer_index_start=6,
    loop_layer_index_end=12, loop_gate_rank=8, log_scaling_n_floor=4, vocab_size=300, unpadded_vocab_size=290,
    eos_token_id=7,
)
MXFP8_LAYERS = range(14, 18)  # come il modello vero: gli ultimi 4 layer in MXFP8


def make_hf_model(seed=0):
    from transformers import Inkling2LoopConfig, Inkling2LoopForConditionalGeneration

    torch.manual_seed(seed)
    cfg = Inkling2LoopConfig(
        text_config=TEXT,
        vision_config=dict(text_hidden_size=64, hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                           intermediate_size=32),
    )
    cfg.text_config._attn_implementation = "eager"
    model = Inkling2LoopForConditionalGeneration(cfg).float().eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "vision" in name:
                continue
            if p.dim() == 1 and ("norm" in name and "weight" in name):
                p.copy_(1 + 0.2 * torch.randn_like(p))
            elif name.endswith("e_score_correction_bias"):
                p.copy_(0.1 * torch.randn_like(p))
            elif "scale" in name and "norm" in name:
                p.copy_(1 + 0.3 * torch.randn_like(p))
            elif "query" in name:
                p.copy_(0.5 * torch.randn_like(p))
            elif "experts" in name:
                p.copy_(0.15 * torch.randn_like(p))
            else:
                p.copy_(torch.randn_like(p) * (0.3 if p.dim() == 1 else (1.0 / p.shape[-1]) ** 0.5 * 1.2))
        for name, buf in model.named_buffers():
            if name.endswith("e_score_correction_bias"):
                buf.copy_(0.1 * torch.randn_like(buf))
    return model


def quantize_hf_experts(model):
    """Quantizza gli esperti del modello HF e li sostituisce con la versione dequantizzata.
    Ritorna {layer: dict di tensori nel formato del checkpoint originale}."""
    from seppia.formats import dequant_mxfp8, dequant_nvfp4

    out = {}
    layers = model.model.language_model.layers
    with torch.no_grad():
        for li, layer in enumerate(layers):
            ex = layer.mlp.experts
            gu = ex.gate_up_proj.data  # [E, 2I, H] (gate poi up)
            dn = ex.down_proj.data
            E, twoI, H = gu.shape
            I = twoI // 2
            # interlaccia come nel checkpoint: riga 2j = gate j, 2j+1 = up j
            gu_il = torch.stack([gu[:, :I], gu[:, I:]], dim=2).reshape(E, twoI, H)
            ck = {}
            for tag, w in (("w13", gu_il), ("w2", dn)):
                ws, ss, deq, amax = [], [], [], []
                for e in range(E):
                    if li in MXFP8_LAYERS:
                        q, s = quantize_mxfp8(w[e]); d = dequant_mxfp8(q, s)
                    else:
                        q, s, f = quantize_nvfp4(w[e]); d = dequant_nvfp4(q, s, f); amax.append(f * 2688.0)
                    ws.append(q); ss.append(s); deq.append(d)
                deq = torch.stack(deq)
                if tag == "w13":
                    ex.gate_up_proj.copy_(torch.cat([deq[:, 0::2], deq[:, 1::2]], dim=1))
                else:
                    ex.down_proj.copy_(deq)
                if li in MXFP8_LAYERS:
                    ck[f"{tag}_weight"] = torch.stack(ws).view(torch.float8_e4m3fn)
                    ck[f"{tag}_weight_scale"] = torch.stack(ss)
                else:
                    ck[f"{tag}_weight"] = torch.stack(ws)
                    ck[f"{tag}_weight_scale"] = torch.stack(ss).view(torch.float8_e4m3fn)
                    ck[f"{tag}_weight_amax"] = torch.tensor(amax)
                    ck[f"{tag}_weight_outer_scale_denominator"] = torch.tensor(2688.0)
            out[li] = ck
    return out


def write_original_checkpoint(model, expert_ck, path):
    """Salva con save_pretrained (nomi originali) e sostituisce gli esperti con le versioni quantizzate."""
    model.save_pretrained(path)
    files = [f for f in os.listdir(path) if f.endswith(".safetensors")]
    sd = {}
    for f in files:
        sd.update(load_file(os.path.join(path, f)))
        os.remove(os.path.join(path, f))
    for f in os.listdir(path):
        if f.endswith(".index.json"):
            os.remove(os.path.join(path, f))
    expert_keys = [k for k in sd if ".experts." in k]
    prefixes = {}
    for k in expert_keys:
        import re
        m = re.search(r"(.*layers\.(\d+)\.mlp\.experts\.)", k)
        prefixes[int(m.group(2))] = m.group(1)
        del sd[k]
    for li, ck in expert_ck.items():
        for name, t in ck.items():
            sd[prefixes[li] + name] = t.contiguous()
    keys = sorted(sd)
    half = len(keys) // 2  # due shard, per testare la lettura multi-file
    save_file({k: sd[k] for k in keys[:half]}, os.path.join(path, "model-00001-of-00002.safetensors"))
    save_file({k: sd[k] for k in keys[half:]}, os.path.join(path, "model-00002-of-00002.safetensors"))
    return keys
