"""Kernel lanciati per token e tempo GPU, raggruppati per origine (profiler di PyTorch, CPU degli esperti esclusa).

    python benchmarks/gpu_profile.py [--no-fuse] [--bf16-dense] [--ctx 8192]

Serve a vedere dove va il tempo della GPU: il decode è dominato dal numero di kernel minuscoli, non dalla banda.
Gli esperti calcolati sulla CPU sono esclusi, quindi i tempi sono quelli lato GPU.
"""

import argparse
import collections

import torch
from common import add_engine_args, describe, make_engine
from torch.profiler import ProfilerActivity, profile

from seppia.sampling import SamplingParams

ap = argparse.ArgumentParser()
add_engine_args(ap)
a = ap.parse_args()
a.ctx = min(a.ctx, 8192)
eng = make_engine(a)
eng.experts.cpu_compute = lambda li, x, idx, w, on, out: out.zero_()
greedy = SamplingParams(temperature=0)
eng.generate(eng.chat_ids([{"role": "user", "content": "Spiega in breve cos'è un buco nero."}]), 40, greedy, stop_ids=set())
assert eng.graph.ready and not eng.graph.failed, "i CUDA graph non sono attivi"
N = 6
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(N):
        eng.decode(1000)
    torch.cuda.synchronize()
events = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]


def group(name: str) -> str:
    if name.startswith("triton_"):
        return "Triton (regioni fuse)"
    for key, label in (("gateup_kernel", "MoE gate/up (mio)"), ("down_kernel", "MoE down (mio)"),
                       ("decode_attn", "decode-attention (mio)"), ("w8_gemv", "GEMV int8 (mio)"),
                       ("gemv", "cuBLAS gemv"), ("gemm", "cuBLAS gemm"), ("cutlass", "cuBLAS gemm"),
                       ("Memcpy", "Memcpy"), ("Memset", "Memset")):
        if key in name:
            return label
    return "PyTorch: " + name.split("<")[0].replace("void ", "")[:48]


by = collections.defaultdict(lambda: [0, 0.0])
for e in events:
    g = group(e.name)
    by[g][0] += 1
    by[g][1] += e.device_time
print(f"CONFIG {describe(a)}")
print(f"RISULTATO kernel per token {len(events) / N:.0f}; tempo GPU occupato per token {sum(e.device_time for e in events) / N / 1000:.1f} ms; "
      f"sotto i 6 microsecondi {100 * sum(e.device_time < 6 for e in events) / len(events):.0f}%")
for name, (count, us) in sorted(by.items(), key=lambda x: -x[1][1])[:14]:
    print(f"RISULTATO {name:58s} {count / N:6.0f} lanci {us / N / 1000:6.2f} ms")
