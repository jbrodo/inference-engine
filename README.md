# Seppia 🦑 — inference engine per Inkling 2 Mini su RTX 3080 Ti

Seppia esegue **Inkling 2 Mini** (Thinking Machines, MoE da 26,4B parametri, ~3–5B attivi per token) su una GPU
consumer da 12 GB, usando la RAM di sistema e la CPU per la parte del modello che in VRAM non entra.

È tarato sulla tua macchina: **RTX 3080 Ti 12 GB · 64 GB DDR4 · Intel i9**.

## Perché serve un motore dedicato

| Vincolo | Conseguenza |
|---|---|
| Il modello pesa ~20 GB (esperti NVFP4/MXFP8) e la 3080 Ti ha 12 GB | Non entra in VRAM: serve un offload intelligente |
| Ampere (sm_86) **non ha tensor core FP4/FP8** | I pesi restano compressi e vengono decompressi nei registri (W4A16/W8A16) |
| Il caricatore di `transformers` dequantizza tutti gli esperti in BF16 | ~52 GB: inutilizzabile. Seppia tiene gli esperti quantizzati |
| Architettura insolita: transformer *a loop* (24 layer → 48 applicazioni), attention residuals, message gate tra le passate, bias di posizione relativa, sink, short-conv | Nessun motore generico la gestisce in modo ottimale sul tuo hardware |

## Come funziona

```
                     ┌────────────────────────── GPU (12 GB) ───────────────────────────┐
 token ─► embedding  │ attention (sliding 1024 / full), conv, residual, router  ~2,4 GB │
   (RAM, 0,9 GB)     │ KV cache statica (32k token)                             ~1,2 GB │
                     │ esperti "caldi" NVFP4/MXFP8 in pool di slot              ~6-7 GB │
                     │ kernel GEMV fuso: dequant nei registri + SwiGLU softcap          │
                     └───────────────▲──────────────────────────────┬───────────────────┘
                                     │ risultato (9 KB)             │ indici + attivazione (9 KB)
                     ┌───────────────┴──────── CPU i9 + 64 GB ──────▼───────────────────┐
                     │ esperti "freddi" in RAM (pinned), kernel AVX2 / AVX-VNNI          │
                     │ calcolati IN PARALLELO agli esperti in VRAM                       │
                     └──────────────────────────────────────────────────────────────────┘
```

* **Piano della VRAM misurato all'avvio**: densi + KV cache prima, poi tutta la VRAM rimanente (meno una riserva)
  diventa un pool di slot per gli esperti.
* **Quali esperti in VRAM**: knapsack sul tempo CPU risparmiato per byte. I layer 6–17 girano **3 volte per token**
  (loop), quindi hanno la priorità; con un profilo di routing (`seppia profile`, poi aggiornato automaticamente
  dall'uso) vincono gli esperti che il *tuo* carico usa di più.
* **Decode**: CUDA graph a segmenti (97 lanci di grafo per token invece di migliaia di kernel da Python). A ogni
  blocco MoE la GPU calcola gli esperti residenti mentre la CPU calcola gli altri.
* **Decode fuso**: il decode di un token lancerebbe circa 11.800 kernel minuscoli (normalizzazioni, convoluzioni,
  attention residuals). Le parti fra un kernel mio e l'altro sono funzioni pure compilate con `torch.compile`, che
  le fonde (circa 4.100 kernel per token). La prima volta la compilazione richiede circa 30 secondi (poi è in cache
  in `~/.cache/seppia/inductor`); se non è disponibile si prosegue senza (`--no-fuse` la disattiva).
* **Pesi densi int8**: attention, gate di uscita e lm_head (2,3 GB in bf16, riletti 48 volte per token) sono int8 con
  una scala per riga: si leggono metà dei byte e si liberano circa 1,1 GB di VRAM per altri esperti. Differenza di
  qualità misurata: KL media 0,0025 contro 0,0019 di due esecuzioni identiche in bf16 (`--bf16-dense` la evita).
* **Attention di decode**: kernel split-K dedicato (flash-decoding) in fp32 con maschera, bias relativo, sink e GQA
  in un solo passaggio; salta le posizioni vuote, quindi il costo segue la lunghezza reale del contesto.
* **Prefill**: blocchi da 2048 token; per un esperto non residente usato da molti token conviene copiarlo via PCIe
  (≈0,2 ms per 4,5 MB) e usare i tensor core, invece di calcolarlo sulla CPU.
* **Chat multi-turno**: se il nuovo prompt estende la conversazione già in cache, viene elaborata solo la parte nuova.
* **API compatibile OpenAI** con streaming: funziona con Open WebUI, Continue, LibreChat, il client `openai`.

## Requisiti

* **Linux o WSL2** (Windows nativo non è supportato: le estensioni si compilano con gcc + nvcc).
* Driver NVIDIA recente, **CUDA toolkit** (nvcc) della stessa versione major del tuo PyTorch.
* Python ≥ 3.10, PyTorch ≥ 2.6 con CUDA, `transformers` ≥ 5.24 (contiene il modello `inkling2_loop`), un compilatore
  C/C++ (anche per `torch.compile`).
* ~40 GB di disco (checkpoint originale + formato Seppia; l'originale si può cancellare dopo la conversione).
* RAM: 15,7 GB di esperti (copiati in memoria pinned) + ~1 GB di embedding. Con 64 GB stai largo.

## Installazione e primo avvio

```bash
git clone <questo repo> seppia && cd seppia
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

# 1. scarica i pesi ufficiali (~20 GB)
huggingface-cli download thinkingmachines/Inkling-2-Mini --local-dir ~/models/Inkling-2-Mini

# 2. converti nel formato Seppia (una volta sola; esperti impacchettati per mmap/DMA, restano NVFP4/MXFP8)
seppia convert ~/models/Inkling-2-Mini ~/models/inkling-seppia

# 3. verifica kernel CUDA, kernel CPU e CUDA graph sulla TUA GPU (compila le estensioni al primo avvio, ~1-2 min)
seppia selftest ~/models/inkling-seppia

# 4. (consigliato) profila il routing: sceglie gli esperti da tenere in VRAM
seppia profile ~/models/inkling-seppia              # corpus interno IT/EN/codice (sostituisce il profilo precedente)
seppia profile ~/models/inkling-seppia --file miei_prompt.txt   # meglio: prompt tipici tuoi

# 5. usa il modello
seppia chat ~/models/inkling-seppia
seppia run ~/models/inkling-seppia "Spiegami il teorema di Bayes con un esempio"
seppia serve ~/models/inkling-seppia --port 8000     # http://127.0.0.1:8000/v1
seppia bench ~/models/inkling-seppia                 # misura prefill e decode
```

Il server restituisce il ragionamento del modello nel campo `reasoning_content` e la risposta in `content`. Non ha
autenticazione: per default rifiuta le richieste che arrivano da una pagina web (intestazione `Origin`) e, se ascolta
solo su localhost, quelle con un `Host` diverso. Per usarlo da una web app nel browser: `--cors-origin
http://localhost:3000`; per un nome di host aggiuntivo: `--allow-host`. Se lo apri su una rete (`--host 0.0.0.0`),
chiunque la raggiunga può usare il modello.

Client OpenAI:

```python
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="x")
r = c.chat.completions.create(model="inkling-2-mini", messages=[{"role": "user", "content": "Ciao!"}], stream=True)
for ch in r:
    print(ch.choices[0].delta.content or "", end="")
```

## Tuning per RTX 3080 Ti + i9 + DDR4

| Leva | Effetto | Consiglio |
|---|---|---|
| `--ctx` | La KV cache è preallocata: ~33 KB/token per i layer full + 170 MB fissi per gli sliding | 32k di default; con `--ctx 8192` liberi ~0,8 GB → ~180 esperti in più in VRAM |
| Monitor collegato alla 3080 Ti | Il desktop usa 0,3–1 GB di VRAM | La riserva predefinita è 1,5 GB; se puoi, collega il monitor alla grafica integrata, altrimenti prova `--vram-reserve 2.0` |
| `--threads` | Il decode CPU è limitato dalla banda della RAM | Numero di **P-core** (es. 8 su 12900K/13900K). Gli E-core aiutano poco e aumentano la latenza |
| XMP/EXPO nel BIOS | DDR4-3200 dual channel dovrebbe dare ≈ 38-42 GB/s in lettura; senza XMP o con un solo canale ≈ 25 | Il decode CPU è limitato dalla banda: misuralo con `seppia bench` (riga «CPU: … GB/s») o con un test di lettura della RAM. Sul PC di sviluppo la lettura saturava a 25,6 GB/s |
| Slot PCIe | Il prefill copia esperti via PCIe (circa 12 GB/s su Gen3 x16, 25 su Gen4) | La GPU deve stare in uno slot x16 collegato alla CPU. Con CPU Intel di 10ª generazione il bus è comunque Gen3 |
| `--bf16-dense` | Pesi densi in bf16 invece che int8 | Un po' più di qualità, circa 1,1 GB di VRAM in meno per gli esperti e decode più lento |
| `--no-fuse` | Disattiva `torch.compile` nel decode | Solo se la compilazione dà problemi |
| `--cpu-int8` | Kernel CPU con attivazioni int8 (~1% di errore per layer) | Solo se `seppia bench` mostra che la CPU, non la RAM, è il collo di bottiglia |
| `seppia profile` | Esperti in VRAM scelti sul tuo carico | Sostituisce il profilo salvato: rifallo se cambi tipo d'uso. Durante l'uso il profilo si aggiorna da solo, e il vecchio uso conta la metà dopo circa 10 mila token nuovi |

### Budget di memoria indicativo (12 GB)

| Voce | GB |
|---|---|
| Pesi densi (attention, router, gate, lm_head) | ~2,4 |
| KV cache 32k token | ~1,2 |
| Riserva (attivazioni, cuBLAS, CUDA graph) | 1,5 |
| **Esperti in VRAM** | **~5,9** (circa 1300 dei 3072 esperti, in gran parte dei layer del loop) |

All'avvio Seppia stampa il piano reale (esperti per layer, stima dei millisecondi CPU/GPU per token).

### Prestazioni misurate

RTX 3080 Ti, i9-10900K (10 thread), impostazioni predefinite salvo dove indicato. Decode su testi veri (italiano,
inglese, codice) diversi da quelli del profilo:

| Configurazione | Decode | Esperti serviti dalla VRAM |
|---|---|---|
| Versione iniziale (bf16, senza fusione), con `seppia profile` | circa 20,6 token/s | 76% |
| **Predefinita** (fusione + pesi int8), con `seppia profile` | **circa 26 token/s** | 77% |
| **`--ctx 8192`** (consigliata se non ti serve un contesto lungo) | **circa 31 token/s** | 81% |
| Predefinita, senza profilo di routing | circa 24 token/s | 72% (senza fusione né int8: 16-17 token/s, 67%) |

Prefill: circa 600 token/s con 6000 token. Il tempo per token è la somma di GPU (circa 14 ms) e CPU (esperti non in
VRAM, letti dalla RAM a circa 25 GB/s): se il decode è basso, controlla XMP e thread. Per confronto, `llama.cpp` con
il GGUF `UD-IQ3_XXS` di Unsloth (esperti a circa 3 bit invece di 4,5, quindi qualità diversa) dà sulla stessa
macchina circa 1000 token/s di prefill e 46-49 token/s di decode (`llama-bench`, `--fit`).
`--ctx 8192 --vram-reserve 1.0` esaurisce la memoria con un prompt lungo dopo uno corto: non usarlo.
`seppia bench` usa token casuali: senza `--no-adaptive` salva alla chiusura un profilo ricavato da quelli.

### Ricompressione degli ultimi layer (opzionale)

I layer 20-23 del checkpoint ufficiale hanno gli esperti in MXFP8 (8,25 bit, 1 GB a layer): sono quelli che la CPU
legge più volentieri, perché pochi stanno in VRAM. `seppia requant` crea una copia con quei layer in NVFP4 (4,5 bit):

```bash
seppia requant ~/models/inkling-seppia ~/models/inkling-seppia-nvfp4
```

Misurato sul PC di sviluppo: errore relativo sui pesi 9,6% per matrice; qualità (KL media su testi veri) 0,0039
contro 0,0026 e stesso token migliore nel 98,3% dei casi contro il 99,6%; decode circa **+17%** con il contesto
predefinito (30,5 contro 26,1 token/s) e circa +11% con `--ctx 8192` (31,7 contro 28,5). L'originale non viene toccato.

## Correttezza

La reimplementazione del forward è verificata contro il modeling ufficiale di `transformers`
(`Inkling2LoopForConditionalGeneration`) su un modello con la stessa architettura in miniatura, generato a partire da
un checkpoint nel formato originale (nomi `model.llm.*`, esperti NVFP4 + MXFP8):

```bash
pip install pytest && pytest tests/ -s
```

* `test_model.py`: logit identici a transformers (errore ~4e-5 in fp32) in prefill intero, a blocchi e decode token
  per token, con il ring della sliding window che si riavvolge; include la specifica del kernel di decode-attention.
* `test_hybrid.py`: metà esperti "in VRAM" e metà sul kernel CPU C++, percorsi decode e prefill, ripianificazione.
* `test_engine.py`: generazione greedy identica a transformers, riuso del prefisso tra turni.
* `test_cpu_kernels.py`: kernel AVX2 contro il riferimento (esatto: ~3e-7).
* `test_w8.py`: kernel int8 contro il riferimento, anche dentro `torch.compile` e un CUDA graph (serve una GPU).
* `test_fused.py`: decode fuso contro decode normale in fp32 (errore ~1e-6; serve una GPU).
* `test_server.py`: API OpenAI, streaming, stringhe di stop, parametri `null`, errori, limite del contesto, rifiuto
  delle richieste da pagine web, ragionamento separato dalla risposta.
* `test_dequant.py`: decompressione degli esperti contro il caricatore ufficiale di transformers, su byte casuali
  (indipendente dalle funzioni di Seppia), e file estranei nella cartella del modello.
* `test_profile.py`: profili di routing, scelta degli esperti per byte di VRAM, separazione del ragionamento.

I kernel CUDA sono compilati per sm_86 senza spill di registri, ma **non ho potuto eseguirli su una GPU**:
`seppia selftest` li confronta con i riferimenti in torch sulla tua 3080 Ti, e confronta il decode con CUDA graph
con quello eager sul modello vero. Fallo come primo passo; se un controllo fallisce, `--no-graphs` disattiva i grafi.

## Struttura

```
seppia/
  __main__.py   entry point per `python -m seppia`
  cli.py        comandi `convert`, `chat`, `run`, `serve`, `bench`, `profile`, `selftest`
  convert.py     checkpoint HF -> dense.safetensors + experts.bin (rinomine riprese da transformers)
  formats.py     NVFP4 / MXFP8: layout dei record, dequant e quantizzazione di riferimento
  loader.py      caricamento dei tensori densi e degli esperti dal formato convertito
  model.py       forward di Inkling2Loop con cache statiche, attention con bias/sink, loop + message gate
  moe.py         backend ibrido: pool VRAM, kernel GPU, kernel CPU in parallelo, streaming in prefill, planner
  engine.py      caricamento, piano della VRAM, prefill/decode, CUDA graph a segmenti, generazione
  messages.py    formattazione dei messaggi e separazione di ragionamento e risposta
  sampling.py    parametri e strategie di campionamento
  server.py      API OpenAI (stdlib)
  tools.py       selftest, bench, profile
  fused.py       decode di un token con funzioni pure compilate da torch.compile
  w8.py          pesi densi int8 per riga e operazione registrata per torch.compile
  messages.py    separazione di ragionamento e risposta
csrc/cpu/moe_cpu.cpp        esperti su CPU: AVX2/FMA/F16C, AVX-VNNI, OpenMP
csrc/cuda/moe_kernels.cu    GEMV MoE fuso W4A16/W8A16, riduzione, dequant per il prefill
csrc/cuda/attention.cu      decode-attention split-K con bias relativo, sink e GQA
csrc/cuda/w8.cu             prodotto matrice-vettore con pesi int8 per riga
```

## Limiti attuali

* Solo testo: la torre di visione non è ancora caricata.
* Una sequenza alla volta (uso personale); niente batching di più utenti.
* Nessuna decodifica speculativa.
* Prefill: GEMM BF16 dopo dequantizzazione dell'esperto; un kernel W4A16 su tensor core (stile Marlin) lo
  renderebbe più veloce.

## Licenza dei pesi

I pesi di Inkling 2 Mini sono di Thinking Machines Lab; verifica la licenza sulla pagina Hugging Face del modello.
