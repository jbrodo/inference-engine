#!/usr/bin/env bash
# Rieseguire tutta la serie di benchmark. Richiede la GPU libera (nessuna chat o server Seppia aperti) e circa 30 minuti.
#
#   source .venv/bin/activate && export CC=gcc-13 CXX=g++-13
#   benchmarks/run_all.sh [--gguf FILE.gguf] [--nvfp4-model DIR] [--model DIR]
#
# I risultati grezzi vanno in benchmarks/results/<data>/: un file per misura, con le righe "RISULTATO" e "CONFIG".
# Se la serie si interrompe, rilanciarla con --resume [--out CARTELLA]: le misure già complete si saltano.
set -u
cd "$(dirname "$0")/.."
MODEL="$HOME/models/inkling-seppia"
NVFP4="$HOME/models/inkling-seppia-nvfp4"
IQ3="$HOME/models/inkling-seppia-iq3"  # prodotto da `seppia convert-gguf` con --gguf
GGUF=""
RESUME=0
OUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --gguf) GGUF="$2"; shift 2;;
    --nvfp4-model) NVFP4="$2"; shift 2;;
    --iq3-model) IQ3="$2"; shift 2;;
    --model) MODEL="$2"; shift 2;;
    --resume) RESUME=1; shift;;
    --out) OUT="$2"; shift 2;;
    *) echo "opzione sconosciuta: $1"; exit 2;;
  esac
done
OUT="${OUT:-benchmarks/results/$(date +%F)}"
mkdir -p "$OUT"
export PYTHONDONTWRITEBYTECODE=1
REF="$OUT/riferimento.pt"
n=0
run() {  # run NOME comando...
  n=$((n + 1)); local name; name=$(printf '%02d-%s' "$n" "$1"); shift
  # il riferimento di qualità è un file: se manca va rifatto anche se il suo resoconto c'è già
  if [ "$name" != "${name%qualita-riferimento}" ] && [ ! -s "$REF" ]; then RESUME_THIS=0; else RESUME_THIS=$RESUME; fi
  if [ "$RESUME_THIS" = 1 ] && [ -s "$OUT/$name.txt" ] && grep -q '^RISULTATO' "$OUT/$name.txt"; then echo "== $name (già fatto)"; return; fi
  echo "== $name"; "$@" 2>&1 | grep -E '^(CONFIG|RISULTATO|SISTEMA)|Error|Traceback' > "$OUT/$name.txt" || true
  grep -E '^(CONFIG|RISULTATO)' "$OUT/$name.txt" | tail -4
}
D="python benchmarks/decode.py --model $MODEL"

run hardware python benchmarks/hardware.py
[ -n "$GGUF" ] && run llamacpp python benchmarks/llamacpp.py --gguf "$GGUF" --ctx 8192

# progressione delle ottimizzazioni (stesso modello, contesto predefinito 32768)
run decode-iniziale        $D --no-fuse --bf16-dense
run decode-solo-int8       $D --no-fuse
run decode-solo-fusione    $D --bf16-dense
run decode-predefinito     $D
run decode-senza-profilo   $D --profile none
run decode-ctx8192         $D --ctx 8192
[ -d "$NVFP4" ] && run decode-nvfp4 python benchmarks/decode.py --model "$NVFP4"
[ -d "$NVFP4" ] && run decode-nvfp4-ctx8192 python benchmarks/decode.py --model "$NVFP4" --ctx 8192
# limite lato GPU: esperti su CPU esclusi (risultati sbagliati, solo tempi)
run minimo-gpu-iniziale    $D --ctx 8192 --no-fuse --bf16-dense --no-cpu
run minimo-gpu-predefinito $D --ctx 8192 --no-cpu

run kernel-iniziale   python benchmarks/gpu_profile.py --model "$MODEL" --no-fuse --bf16-dense
run kernel-predefinito python benchmarks/gpu_profile.py --model "$MODEL"
run ripartizione-tempo python benchmarks/breakdown.py --model "$MODEL" --ctx 8192

# qualità: riferimento = bf16, decode normale, modello originale
run qualita-riferimento python benchmarks/quality.py reference --ref "$REF" --model "$MODEL" --no-fuse --bf16-dense
run qualita-rumore-di-base python benchmarks/quality.py compare --ref "$REF" --model "$MODEL" --no-fuse --bf16-dense
run qualita-solo-fusione   python benchmarks/quality.py compare --ref "$REF" --model "$MODEL" --bf16-dense
run qualita-solo-int8      python benchmarks/quality.py compare --ref "$REF" --model "$MODEL" --no-fuse
run qualita-predefinito    python benchmarks/quality.py compare --ref "$REF" --model "$MODEL"
[ -d "$NVFP4" ] && run qualita-nvfp4 python benchmarks/quality.py compare --ref "$REF" --model "$NVFP4"
[ -d "$IQ3" ] && run qualita-iq3 python benchmarks/quality.py compare --ref "$REF" --model "$IQ3"
rm -f "$REF"
# GGUF convertito: velocità e confronto con llama.cpp sullo stesso file
[ -d "$IQ3" ] && run decode-iq3 python benchmarks/decode.py --model "$IQ3"
[ -d "$IQ3" ] && run decode-iq3-ctx8192 python benchmarks/decode.py --model "$IQ3" --ctx 8192
[ -d "$IQ3" ] && [ -n "$GGUF" ] && run confronto-gguf python benchmarks/gguf_compare.py --gguf "$GGUF" --model "$IQ3"
echo "risultati in $OUT"
