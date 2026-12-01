"""Dove va il tempo di un token: attesa della GPU, lavoro CPU (kernel degli esperti) e lancio dei grafi.

    python benchmarks/breakdown.py [--ctx 8192] ...

Sostituisce `GraphDecoder.replay` con una copia che misura i tempi dei suoi tratti: va aggiornata se `replay` cambia.
Il tempo di un token è circa la SOMMA di GPU e CPU, perché il layer successivo dipende dal risultato degli esperti
calcolati sulla CPU.
"""

import argparse
import time

import torch
from common import add_engine_args, describe, make_engine

from seppia.engine import GraphDecoder
from seppia.sampling import SamplingParams

ap = argparse.ArgumentParser()
add_engine_args(ap)
a = ap.parse_args()
eng = make_engine(a)
T = dict(launch=0.0, wait=0.0, cpu=0.0, kern=0.0, n=0, blocks=0, cpu_blocks=0, nexp=0, bytes=0)


def replay(self, tok):
    ex = self.e.experts
    pc = time.perf_counter
    self.x_in.copy_(self.e.model.embed(torch.tensor([tok])))
    self.qpos_host[0] = self.e.session.pos
    self.qpos_in.copy_(self.qpos_host, non_blocking=True)
    for kind, g, s in self.segments:
        t0 = pc()
        g.replay()
        T["launch"] += pc() - t0
        if s is None:
            continue
        if kind == "A":
            self.events[s].record()
            continue
        t0 = pc()
        self.events[s].synchronize()
        T["wait"] += pc() - t0
        T["blocks"] += 1
        li, idx_h = self.calls[s], self.h_idx[s]
        t0 = pc()
        on_cpu = ex.on_cpu_mask(li, idx_h)
        if bool(on_cpu.any()):
            T["cpu_blocks"] += 1
            tk = pc()
            ex.cpu_compute(li, self.h_x[s], idx_h, self.h_wts[s], on_cpu, self.h_out[s])
            T["kern"] += pc() - tk
            n = len(set(idx_h[on_cpu].tolist()))
            T["nexp"] += n
            T["bytes"] += n * ex.store.layouts[li].record_bytes
            self.cpu_dev[s].copy_(self.h_out[s], non_blocking=True)
            self.cpu_dirty[s] = True
        elif self.cpu_dirty[s]:
            self.cpu_dev[s].zero_()
            self.cpu_dirty[s] = False
        T["cpu"] += pc() - t0
    T["n"] += 1
    return self.logits[0]


GraphDecoder.replay = replay
greedy = SamplingParams(temperature=0)
ids = eng.chat_ids([{"role": "user", "content": "Spiegami come funziona un motore a combustione interna, in modo dettagliato."}])
eng.generate(ids, 40, greedy, stop_ids=set())
for k in T:
    T[k] = 0
_, st = eng.generate(ids, 160, greedy, stop_ids=set())
n = T["n"]
print(f"CONFIG {describe(a)}")
print(f"RISULTATO {n} token, {st['decode_tok_s']:.1f} token/s = {1000 / st['decode_tok_s']:.1f} ms/token")
print(f"RISULTATO per token: lancio dei grafi {1000 * T['launch'] / n:.1f} ms | attesa della GPU {1000 * T['wait'] / n:.1f} ms | "
      f"lavoro CPU {1000 * T['cpu'] / n:.1f} ms (blocchi MoE con esperti su CPU: {T['cpu_blocks'] / n:.0f} su {T['blocks'] / n:.0f})")
print(f"RISULTATO kernel CPU puro {1000 * T['kern'] / n:.1f} ms per {T['nexp'] / n:.0f} esperti ({T['bytes'] / n / 1e6:.0f} MB): "
      f"{T['bytes'] / T['kern'] / 1e9:.1f} GB/s effettivi")
