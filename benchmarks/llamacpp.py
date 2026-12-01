"""Confronto con llama.cpp sullo stesso hardware, con gli stessi testi di `decode.py`.

    python benchmarks/llamacpp.py --gguf FILE.gguf [--llama-dir DIR] [--lib-dir DIR] [--ctx 8192]

Fa due misure:
* `llama-bench` (prefill 512 token e decode 256 token su token casuali): il numero standard, ma non sono testi veri;
* `llama-server` con le stesse opzioni di Unsloth Studio (`--flash-attn on --fit on --no-context-shift`), una
  richiesta per prompt, 200 token in greedy, velocità del decode letta dai `timings` del server.

Seppia non legge i GGUF: questo è il numero di riferimento di un altro motore con pesi molto più compressi (per
IQ3_XXS circa 3 bit per peso negli esperti invece di 4,5), quindi di qualità diversa. Le librerie CUDA di llama.cpp
(qui CUDA 13) possono stare in un'altra installazione: si indicano con --lib-dir.
"""

import argparse
import glob
import json
import os
import re
import subprocess
import time
import urllib.request

from common import HOME, NEW_TOKENS, PROMPTS

ap = argparse.ArgumentParser()
ap.add_argument("--gguf", required=True)
ap.add_argument("--llama-dir", default=os.path.join(HOME, ".unsloth", "llama.cpp", "build", "bin"))
ap.add_argument("--lib-dir", default=None, help="cartella con libcudart/libcublas richieste da llama.cpp")
ap.add_argument("--ctx", type=int, default=8192)
ap.add_argument("--port", type=int, default=8137)
a = ap.parse_args()

lib = a.lib_dir
if lib is None:
    found = glob.glob(os.path.join(HOME, ".unsloth", "studio", "**", "nvidia", "cu13", "lib", "libcudart.so.13*"),
                      recursive=True)
    lib = os.path.dirname(found[0]) if found else ""
env = dict(os.environ, LD_LIBRARY_PATH=":".join(p for p in (a.llama_dir, lib, os.environ.get("LD_LIBRARY_PATH", "")) if p))

print(f"CONFIG llama.cpp {os.path.basename(a.gguf)}, ctx {a.ctx}, --fit, flash attention")
out = subprocess.run([os.path.join(a.llama_dir, "llama-bench"), "-m", a.gguf, "-p", "512", "-n", "256", "-fa", "1",
                      "-fitt", "512", "-fitc", str(a.ctx), "-r", "5", "-o", "md"],
                     env=env, capture_output=True, text=True).stdout
for line in out.splitlines():
    if re.search(r"\b(pp512|tg256)\b", line):
        cols = [c.strip() for c in line.strip("|").split("|")]
        print(f"RISULTATO llama-bench {cols[-2]}: {cols[-1]} token/s ({cols[3]})")

server = subprocess.Popen([os.path.join(a.llama_dir, "llama-server"), "-m", a.gguf, "-c", str(a.ctx), "--flash-attn", "on",
                           "--no-context-shift", "--parallel", "1", "--fit", "on", "--host", "127.0.0.1",
                           "--port", str(a.port)], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
base = f"http://127.0.0.1:{a.port}"


def post(prompt):
    body = json.dumps({"messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": NEW_TOKENS}).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=300))


try:
    for _ in range(180):
        try:
            urllib.request.urlopen(base + "/health", timeout=2)
            break
        except Exception:  # noqa: BLE001
            time.sleep(1)
    post("Ciao, come va?")  # riscaldamento
    total_n = total_ms = 0.0
    for group, prompts in PROMPTS.items():
        n = ms = 0.0
        for p in prompts:
            t = post(p).get("timings") or {}
            n += max(t.get("predicted_n", 0) - 1, 0)
            ms += t.get("predicted_ms", 0.0)
        print(f"RISULTATO llama-server {group:9s} {1000 * n / ms:6.1f} token/s  ({n:.0f} token)" if ms else
              f"RISULTATO llama-server {group}: il server non ha restituito i timings")
        total_n, total_ms = total_n + n, total_ms + ms
    if total_ms:
        print(f"RISULTATO llama-server TOTALE   {1000 * total_n / total_ms:6.1f} token/s  ({total_n:.0f} token)")
finally:
    server.terminate()
    server.wait(timeout=30)
