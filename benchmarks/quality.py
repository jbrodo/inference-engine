"""Qualità del decode confrontata con un riferimento, a parità di testo (teacher forcing).

    python benchmarks/quality.py reference --ref ref.pt --no-fuse --bf16-dense     # genera il riferimento
    python benchmarks/quality.py compare   --ref ref.pt [--model DIR] [...]        # confronta una configurazione

Il riferimento è il percorso più "puro": pesi bf16, decode normale. Per ogni prompt di QUALITY_PROMPTS si generano 120
token in greedy e si registra il log-softmax dei logit dopo ciascuno; `compare` rifà il decode passo per passo sugli
stessi token e misura: KL(riferimento || prova) media e massima, quota di posizioni con lo stesso token migliore e
quota in cui il token migliore del riferimento è fra i primi 5.

Il rumore di base va misurato confrontando il riferimento con una sua seconda esecuzione identica: non è zero
(ordine delle somme, parte CPU parallela). Una configurazione è "indistinguibile" se la sua KL è vicina a quel valore.
"""

import argparse

import torch
from common import QUALITY_PROMPTS, QUALITY_TOKENS, add_engine_args, describe, make_engine

from seppia.sampling import SamplingParams

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=("reference", "compare"))
ap.add_argument("--ref", required=True, help="file del riferimento (.pt)")
add_engine_args(ap)
a = ap.parse_args()
a.ctx = min(a.ctx, 4096)
N = QUALITY_TOKENS
eng = make_engine(a)
greedy = SamplingParams(temperature=0)


def stepwise_logprobs(ids, tokens):
    eng.reset()
    eng.prefill(ids)
    return torch.stack([eng.decode(t).float().log_softmax(-1).cpu() for t in tokens[: N - 1]])


if a.mode == "reference":
    ref = []
    for p in QUALITY_PROMPTS:
        eng.reset()
        ids = eng.chat_ids([{"role": "user", "content": p}])
        out, _ = eng.generate(ids, N, greedy, stop_ids=set())
        ref.append((ids, out, stepwise_logprobs(ids, out)))
    torch.save(ref, a.ref)
    print(f"RISULTATO riferimento salvato in {a.ref} ({describe(a)})")
else:
    kls, same, top5, tot = [], 0, 0, 0
    for ids, out, base in torch.load(a.ref):
        logits = stepwise_logprobs(ids, out)
        kl = (base.exp() * (base - logits)).sum(-1)
        kls.append(kl)
        tot += kl.numel()
        same += (logits.argmax(-1) == base.argmax(-1)).sum().item()
        top5 += sum(int(base[i].argmax() in logits[i].topk(5).indices) for i in range(kl.numel()))
    kl = torch.cat(kls)
    print(f"CONFIG {describe(a)}")
    print(f"RISULTATO {tot} posizioni | KL media {kl.mean():.5f} | KL massima {kl.max():.4f} | "
          f"stesso token migliore {100 * same / tot:.1f}% | nei primi 5 {100 * top5 / tot:.1f}%")
