"""Limiti fisici della macchina: banda di lettura della RAM, banda PCIe e cosa succede usandole insieme.

    python benchmarks/hardware.py

Il decode sulla CPU legge gli esperti dalla RAM: la sua velocità massima è la banda di lettura. Si misura anche il PCIe
(copia host -> GPU) e CPU+GPU insieme, per sapere se far leggere alla GPU gli esperti dalla RAM aggiungerebbe banda.
"""

import subprocess
import threading
import time

import torch

GB = 1e9


def sh(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


print("SISTEMA CPU:", sh("lscpu | grep 'Model name' | sed 's/.*: *//'"), "|", sh("nproc"), "thread logici")
print("SISTEMA GPU:", sh("nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.max,pcie.link.width.max "
                         "--format=csv,noheader"))
print("SISTEMA governor:", sh("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"), "| RAM totale:",
      sh("grep MemTotal /proc/meminfo | awk '{printf \"%.0f GB\", $2/1e6}'"))
print("SISTEMA software: torch", torch.__version__, "| CUDA", torch.version.cuda)


def read_bw(t, n=5):
    best = 0.0
    for _ in range(n):
        t0 = time.perf_counter()
        t.sum()
        best = max(best, t.numel() * t.element_size() / (time.perf_counter() - t0) / GB)
    return best


size = 4 * 2**30 // 4  # 4 GiB di float32
for threads in (4, 8, 10, 20):
    torch.set_num_threads(threads)
    print(f"RISULTATO lettura RAM, {threads:2d} thread: {read_bw(torch.ones(size)):5.1f} GB/s", flush=True)
torch.set_num_threads(10)
p = torch.ones(size, pin_memory=True)
print(f"RISULTATO lettura RAM, 10 thread, memoria pinned: {read_bw(p):5.1f} GB/s")
g = torch.empty(2**28, device="cuda")
src = p[: 2**28]


def pcie(n=10):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        g.copy_(src, non_blocking=True)
    torch.cuda.synchronize()
    return n * 2**30 / (time.perf_counter() - t0) / GB


pcie(2)
print(f"RISULTATO PCIe host->GPU (pinned): {pcie():5.1f} GB/s")
res = {}


def cpu_job():
    t0, n = time.perf_counter(), 0
    while time.perf_counter() - t0 < 3:
        p[2**28 : 2**28 + 2**27].sum()
        n += 1
    res["cpu"] = n * 2**27 * 4 / (time.perf_counter() - t0) / GB


def gpu_job():
    t0, n = time.perf_counter(), 0
    while time.perf_counter() - t0 < 3:
        g.copy_(src, non_blocking=True)
        n += 1
        torch.cuda.synchronize()
    res["gpu"] = n * 2**30 / (time.perf_counter() - t0) / GB


for name, jobs in (("CPU da sola", [cpu_job]), ("GPU da sola", [gpu_job]), ("CPU + GPU insieme", [cpu_job, gpu_job])):
    res.clear()
    threads = [threading.Thread(target=j) for j in jobs]
    [t.start() for t in threads]
    [t.join() for t in threads]
    total = f" (totale {sum(res.values()):.1f})" if len(res) > 1 else ""
    print(f"RISULTATO {name:18s}: " + ", ".join(f"{k} {v:5.1f} GB/s" for k, v in res.items()) + total)
