"""Un GGUF convertito da `seppia convert-gguf` contro llama.cpp che esegue lo stesso GGUF, token per token.

    python benchmarks/gguf_compare.py --gguf FILE.gguf --model DIR_CONVERTITA [--tokens 60]

Per ogni prompt di QUALITY_PROMPTS si prendono gli stessi token d'ingresso (quelli di Seppia, dal chat template di
transformers) e si fanno generare in greedy a llama-server e a Seppia. Si riporta quanti token iniziali coincidono.

Non ci si aspetta l'identità: Seppia ricodifica gli esperti del GGUF in NVFP4 (nuovo errore di quantizzazione) e i
due motori sommano in ordine diverso. Un valore alto dei token coincidenti conferma tokenizer, template, mappa dei
tensori e architettura; una divergenza dopo pochi token indicherebbe un errore di mappatura.
I due motori non entrano insieme in 12 GB: prima gira llama.cpp, poi Seppia.
"""

import argparse
import glob
import json
import os
import subprocess
import time
import urllib.request

from common import HOME, QUALITY_PROMPTS

ap = argparse.ArgumentParser()
ap.add_argument("--gguf", required=True)
ap.add_argument("--model", required=True, help="cartella prodotta da `seppia convert-gguf`")
ap.add_argument("--llama-dir", default=os.path.join(HOME, ".unsloth", "llama.cpp", "build", "bin"))
ap.add_argument("--lib-dir", default=None)
ap.add_argument("--tokens", type=int, default=60)
ap.add_argument("--ctx", type=int, default=4096)
ap.add_argument("--port", type=int, default=8138)
a = ap.parse_args()

from seppia.engine import Engine, EngineConfig  # noqa: E402
from seppia.sampling import SamplingParams  # noqa: E402

# i token d'ingresso si preparano prima, con il tokenizer del modello convertito (sulla CPU: la GPU serve a llama.cpp)
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(a.model)


def chat_ids(text: str) -> list[int]:
    ids = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True)
    if isinstance(ids, dict) or hasattr(ids, "input_ids"):  # a seconda della versione di transformers
        ids = ids["input_ids"]
    return [int(i) for i in ids]


prompts = [chat_ids(p) for p in QUALITY_PROMPTS]

lib = a.lib_dir
if lib is None:
    found = glob.glob(os.path.join(HOME, ".unsloth", "studio", "**", "nvidia", "cu13", "lib", "libcudart.so.13*"),
                      recursive=True)
    lib = os.path.dirname(found[0]) if found else ""
env = dict(os.environ, LD_LIBRARY_PATH=":".join(p for p in (a.llama_dir, lib, os.environ.get("LD_LIBRARY_PATH", "")) if p))
server = subprocess.Popen([os.path.join(a.llama_dir, "llama-server"), "-m", a.gguf, "-c", str(a.ctx), "--flash-attn", "on",
                           "--no-context-shift", "--parallel", "1", "--fit", "on", "--host", "127.0.0.1",
                           "--port", str(a.port)], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
base = f"http://127.0.0.1:{a.port}"
theirs = []
try:
    for _ in range(180):
        try:
            urllib.request.urlopen(base + "/health", timeout=2)
            break
        except Exception:  # noqa: BLE001
            time.sleep(1)
    for ids in prompts:
        body = json.dumps({"prompt": ids, "n_predict": a.tokens, "temperature": 0, "return_tokens": True,
                           "cache_prompt": False}).encode()
        req = urllib.request.Request(base + "/completion", body, {"Content-Type": "application/json"})
        out = json.load(urllib.request.urlopen(req, timeout=300))
        if isinstance(out, list):  # alcune versioni rispondono con un elemento per prompt
            out = out[0] if out else {}
        theirs.append(out.get("tokens") or [])
finally:
    server.terminate()
    server.wait(timeout=30)
time.sleep(3)

eng = Engine(EngineConfig(a.model, adaptive=False, verbose=False, max_ctx=a.ctx))
greedy = SamplingParams(temperature=0)
total = same = 0
print(f"CONFIG {os.path.basename(a.gguf)} contro {os.path.basename(a.model.rstrip('/'))} (Seppia), {a.tokens} token in greedy")
for i, (ids, ref) in enumerate(zip(prompts, theirs)):
    eng.reset()
    mine, _ = eng.generate(ids, a.tokens, greedy)
    n = 0
    while n < min(len(mine), len(ref)) and mine[n] == ref[n]:
        n += 1
    total += min(len(mine), len(ref), a.tokens)
    same += n
    print(f"RISULTATO prompt {i}: {n} token iniziali coincidenti su {min(len(mine), len(ref))} "
          f"(llama.cpp {len(ref)} token, Seppia {len(mine)})")
    if n < min(len(mine), len(ref)):
        print(f"RISULTATO   prima differenza: llama.cpp {tok.decode(ref[n:n + 6])!r} contro Seppia {tok.decode(mine[n:n + 6])!r}")
if not any(theirs):
    print("RISULTATO llama-server non ha restituito i token (versione senza return_tokens?)")
else:
    print(f"RISULTATO TOTALE {100 * same / max(total, 1):.0f}% dei token coincidono in prefisso")
