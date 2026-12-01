"""Velocità del decode su testi veri (italiano, inglese, codice), con tutta la pipeline reale.

    python benchmarks/decode.py [--model DIR] [--ctx N] [--no-fuse] [--bf16-dense] [--profile none] [--no-cpu]

Per ogni prompt: reset, prefill, 200 token in greedy. Si riporta token/s del solo decode (esclusi prefill e il primo
token) e la quota di richieste agli esperti servita dalla VRAM. Il motore è creato con `adaptive=False`: nessuna
ripianificazione né salvataggio del profilo durante la misura. Prima si fa un giro di riscaldamento (cattura dei grafi).

--no-cpu esclude il calcolo degli esperti sulla CPU (i risultati sono sbagliati): dà il limite inferiore del tempo
lato GPU, cioè la velocità che si avrebbe con tutti gli esperti in VRAM e le stesse attese.
"""

import argparse
import json

import torch
from common import NEW_TOKENS, PROMPTS, add_engine_args, describe, make_engine

from seppia.sampling import SamplingParams

ap = argparse.ArgumentParser()
add_engine_args(ap)
ap.add_argument("--no-cpu", action="store_true", help="esclude gli esperti su CPU (risultati errati, solo tempi)")
ap.add_argument("--json", default=None, help="scrive qui il riepilogo in JSON")
a = ap.parse_args()

eng = make_engine(a)
if a.no_cpu:
    eng.experts.cpu_compute = lambda li, x, idx, w, on, out: out.zero_()
greedy = SamplingParams(temperature=0)
eng.generate(eng.chat_ids([{"role": "user", "content": "Ciao, come va?"}]), 32, greedy, stop_ids=set())
failed = eng.graph is not None and eng.graph.failed
slots = eng.experts.slot_map_host >= 0

print(f"CONFIG {describe(a)}{', senza CPU' if a.no_cpu else ''}")
print(f"CONFIG esperti in VRAM {int(slots.sum())}/{slots.size}, fusione {'sì' if eng.fused else 'no'}, "
      f"CUDA graph {'sì' if eng.graph and not failed else 'NO'}")
tot_tok = tot_s = tot_hit = tot_req = 0
groups = {}
for group, prompts in PROMPTS.items():
    tok = sec = hit = req = 0
    for p in prompts:
        eng.reset()
        eng.experts.counts.zero_()
        _, st = eng.generate(eng.chat_ids([{"role": "user", "content": p}]), NEW_TOKENS, greedy)
        c = eng.experts.counts.cpu().numpy()
        tok += max(st["completion_tokens"] - 1, 0)
        sec += st["decode_s"]
        hit += int(c[slots].sum())
        req += int(c.sum())
    groups[group] = {"token_s": tok / sec, "tokens": tok, "in_vram": hit / req}
    print(f"RISULTATO {group:9s} {tok / sec:6.1f} token/s  ({tok} token, esperti in VRAM {hit / req:.0%})")
    tot_tok, tot_s, tot_hit, tot_req = tot_tok + tok, tot_s + sec, tot_hit + hit, tot_req + req
summary = {"config": describe(a) + (", senza CPU" if a.no_cpu else ""), "token_s": tot_tok / tot_s, "tokens": tot_tok,
           "in_vram": tot_hit / tot_req, "experts_in_vram": int(slots.sum()), "groups": groups,
           "gpu": torch.cuda.get_device_name(0)}
print(f"RISULTATO TOTALE   {summary['token_s']:6.1f} token/s  ({tot_tok} token, esperti in VRAM {summary['in_vram']:.1%})")
if a.json:
    with open(a.json, "w") as f:
        json.dump(summary, f, indent=1)
