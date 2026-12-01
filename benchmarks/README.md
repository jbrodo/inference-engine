# Benchmark di Seppia

Questa cartella contiene gli script con cui sono state misurate velocità e qualità di Seppia, i risultati grezzi e come
leggerli. Tutto gira sulla macchina di sviluppo; i numeri dipendono molto dall'hardware (vedi sotto).

## Macchina di misura

| | |
|---|---|
| CPU | Intel Core i9-10900K, 10 core / 20 thread (AVX2, niente AVX-512 né VNNI) |
| GPU | NVIDIA RTX 3080 Ti, 12 GB; PCIe **3.0** x16 (la CPU non supporta il 4.0) |
| RAM | 64 GB DDR4 |
| Software | torch 2.6.0 + CUDA 12.4, GCC 13, Python 3.12 |
| Modello | `thinkingmachines/Inkling-2-Mini` (NVFP4 + MXFP8), convertito con `seppia convert` |

**Limiti fisici misurati** (`hardware.py`, `results/2026-12-01/01-hardware.txt`):

| Misura | Valore |
|---|---|
| Lettura RAM (da 4 a 20 thread) | 25–28 GB/s: saturata già con 4 thread |
| PCIe host → GPU | 13,1 GB/s |
| CPU e GPU che leggono insieme la RAM | 17,1 + 11,2 = 28,3 GB/s: la GPU toglie banda alla CPU senza aggiungerne |

Il decode sulla CPU legge gli esperti dalla RAM, quindi la sua velocità massima è questa banda. La lettura da RAM
risulta bassa per una DDR4 con XMP attivo (si aspetterebbero 38–42 GB/s): il BIOS merita un controllo.

## Come riprodurre

```bash
source .venv/bin/activate && export CC=gcc-13 CXX=g++-13
benchmarks/run_all.sh --gguf FILE.gguf     # tutta la serie, circa 40 minuti, GPU libera
benchmarks/run_all.sh --resume --gguf FILE.gguf   # se si interrompe, salta le misure già complete
```

`run_all.sh` scrive un file per misura in `results/<data>/`, con le sole righe `CONFIG` e `RISULTATO`. Gli script si
possono usare anche da soli (`python benchmarks/decode.py --help`):

| Script | Cosa misura |
|---|---|
| `hardware.py` | banda di lettura della RAM, PCIe, entrambi insieme |
| `decode.py` | velocità del decode su testi veri (italiano, inglese, codice), con tutta la pipeline |
| `gpu_profile.py` | kernel lanciati per token e tempo GPU per origine (profiler di PyTorch, CPU esclusa) |
| `breakdown.py` | ripartizione del tempo di un token: attesa GPU, calcolo CPU, lancio dei grafi |
| `quality.py` | KL contro un riferimento, a parità di testo (teacher forcing) |
| `llamacpp.py` | `llama-bench` e `llama-server` sullo stesso hardware e sugli stessi testi |
| `gguf_compare.py` | un GGUF convertito da Seppia contro llama.cpp, token per token |

### Metodo

* **Velocità.** Per ogni prompt: reset, prefill, 200 token in greedy. Si riportano i token/s del solo decode (esclusi il
  prefill e il primo token), sommando 8 prompt (1592 token). I testi sono diversi dal corpus usato da `seppia profile`:
  con gli stessi testi la velocità risulterebbe troppo ottimistica. Il motore gira con `adaptive=False` (nessuna
  ripianificazione né salvataggio del profilo durante la misura) e dopo un giro di riscaldamento.
  "Esperti in VRAM" è la quota di richieste agli esperti servita dalla GPU, non il numero di esperti.
* **Qualità.** Per 4 prompt si generano 120 token con la configurazione di riferimento (pesi bf16, decode normale), poi
  ogni configurazione rifà il decode passo per passo *sugli stessi token* e si confronta la distribuzione di
  probabilità: KL media e massima, quota di posizioni con lo stesso token migliore. Il **rumore di base** è il
  riferimento confrontato con una sua seconda esecuzione identica: non è zero (ordine delle somme, CPU parallela).
  Una configurazione è indistinguibile dal riferimento se la sua KL è vicina a quel valore.
* **Confronto con llama.cpp.** Stesso hardware, stessi testi, greedy, contesto 8192, `--fit` e flash attention. llama.cpp
  è un altro motore con un altro file: non è un confronto dello stesso modello (vedi "Cosa non dicono questi numeri").

### Variabilità

Le misure di velocità cambiano di circa ±10% fra esecuzioni a distanza di tempo (stato termico, processi in
background, RAM): lo stesso `llama-server` ha dato 46,3 e 41,9 token/s in due serie. Per questo ogni tabella riporta
confronti fatti nella stessa serie, e i confronti tra serie diverse vanno presi con cautela.

## Risultati (serie del 2026-12-01)

### Decode: dalla versione iniziale alla predefinita

Contesto 32768, riserva 1,5 GB, profilo di routing di `seppia profile`. File `03`–`10`.

| Configurazione | Decode | Esperti in VRAM |
|---|---|---|
| Iniziale: pesi bf16, decode normale | 16,7 token/s | 70,6% |
| + pesi densi int8 | 19,1 token/s | 74,7% |
| + decode fuso (solo questo) | 20,9 token/s | 69,7% |
| **Predefinita**: int8 + decode fuso | **26,2 token/s** | 75,8% |
| Predefinita, senza profilo di routing | 22,6 token/s | 70,3% |
| Predefinita, `--ctx 8192` | 26,5 token/s | 78,5% |
| Copia con i layer 20-23 ricompressi in NVFP4 (`seppia requant`) | 28,3 token/s | 77,8% |
| Copia NVFP4, `--ctx 8192` | **31,4 token/s** | 81,2% |

### Dove va il tempo

`gpu_profile.py` (file `13`, `14`), con la CPU degli esperti esclusa:

| | Kernel per token | Tempo GPU per token |
|---|---|---|
| Iniziale | 11.764 (il 96% sotto i 6 µs) | 27,2 ms |
| Predefinita | 4.059 (il 91% sotto i 6 µs) | 14,4 ms |

Nella versione iniziale quasi tutto era codice PyTorch frammentato (operazioni elementari: circa 11 ms, riduzioni,
concatenazioni); i miei kernel MoE e di attention occupano circa 4,5 ms. La fusione con `torch.compile` toglie la
maggior parte dei lanci. Con la CPU esclusa del tutto (`decode.py --no-cpu`, file `11`, `12`, risultati *sbagliati*,
solo tempi) il decode sarebbe 34,0 token/s nella versione iniziale e 56,0 token/s nella predefinita: è la velocità
che si avrebbe con tutti gli esperti in VRAM.

`breakdown.py` (file `15`), decode predefinito con `--ctx 8192`, 35,2 ms per token:

| Tratto | ms per token |
|---|---|
| Lancio dei grafi CUDA | 2,2 |
| Attesa della GPU (lavoro denso) | 11,2 |
| Calcolo degli esperti sulla CPU (29 blocchi MoE su 48) | 18,5, di cui 15,8 il solo kernel: 24,0 GB/s |

Il resto (circa 3 ms) è campionamento, sincronizzazioni e preparazione del token. GPU e CPU si **sommano**, perché il layer successivo dipende dal risultato degli esperti calcolati sulla CPU. Il kernel
CPU è già vicino alla banda della RAM (25–28 GB/s misurati): l'unico modo di accorciare quel tratto è leggere meno
byte (più esperti in VRAM, formati più compatti) o avere una RAM più veloce.

### Qualità

`quality.py` (file `16`–`22`): KL(riferimento ‖ configurazione) su 476 posizioni di testo reale. Riferimento: pesi
bf16, decode normale, modello originale.

| Configurazione | KL media | KL massima | Stesso token migliore |
|---|---|---|---|
| Rumore di base (il riferimento contro se stesso) | 0,0018 | 0,037 | 98,3% |
| Solo decode fuso | 0,0020 | 0,027 | 98,7% |
| Solo pesi densi int8 | 0,0029 | 0,072 | 98,5% |
| **Predefinita** (fusione + int8) | 0,0027 | 0,057 | 98,3% |
| Copia con i layer 20-23 in NVFP4 | 0,0047 | 0,068 | 97,7% |
| GGUF IQ3_XXS convertito (esperti ricodificati in NVFP4) | **0,0311** | 1,18 | 93,3% |

Le prime quattro righe sono indistinguibili dal rumore; la copia NVFP4 costa poco; il GGUF IQ3_XXS ha una KL circa
sette volte più alta di quella della copia NVFP4, cioè perde molta più informazione (gli esperti `gate_up` a 2–3 bit
hanno errori sui pesi del 19–37%, vedi sotto). Nel confronto va ricordato che la conversione di Seppia ricodifica quegli
esperti in NVFP4 e aggiunge un po' di errore suo.

### llama.cpp con lo stesso GGUF

`llamacpp.py` (file `02`), file `Inkling-2-Mini-UD-IQ3_XXS.gguf` di Unsloth (esperti a circa 3 bit):

| | Seppia (predefinita, `--ctx 8192`) | llama.cpp IQ3_XXS |
|---|---|---|
| Decode su testi veri | 26,5 token/s | 41,9 token/s |
| Decode `llama-bench` (token casuali) | – | 49,3 ± 3,1 token/s |
| Prefill 512 token (`llama-bench`) | – | 958 ± 193 token/s |

Nella serie precedente lo stesso `llama-server` ha dato 46,3 token/s su testi veri. I due modelli hanno quantizzazioni
diverse (4,5 contro circa 3 bit negli esperti): Seppia non sa leggere i GGUF in modo nativo.

### Un GGUF letto da Seppia (`seppia convert-gguf`)

`gguf_compare.py` (file `25`): lo stesso GGUF, con gli stessi token in ingresso, eseguito da llama.cpp e da Seppia dopo
`seppia convert-gguf`, 60 token in greedy: **81% dei token coincidono in prefisso** (da 24 a 60 su 60 a seconda del
prompt; in un'esecuzione precedente 80%). Non ci si aspetta identità: Seppia ricodifica gli esperti in NVFP4 e i due
motori sommano in ordine diverso. La coincidenza conferma tokenizer, chat template, mappa dei tensori e architettura.
Velocità del modello convertito (file `23`, `24`): 24,8 token/s (contesto 32768) e 27,1 (contesto 8192); non ha un
profilo di routing e i suoi esperti pesano come quelli NVFP4 normali, quindi non c'è alcun vantaggio di memoria.

## Misure fatte durante lo sviluppo (non rieseguite dagli script)

Misurate con script temporanei, sulla stessa macchina, durante la messa a punto. Utili come cronologia, non come
risultati riproducibili con questa cartella.

* **Profilo di routing** (`seppia profile`, bf16 senza fusione): decode da 16,6 a circa 20 token/s, esperti in VRAM
  dal 67% al 74–76%, su testi diversi da quelli del profilo.
* **Scelta degli esperti per byte** di VRAM invece che per beneficio: da 19,9–20,1 a 20,6 token/s.
* **Thread del prefill:** il thread che calcola gli esperti nel prefill usava tutti i 20 thread logici invece dei 10
  impostati (`omp_set_num_threads` vale solo per il thread che lo chiama); corretto, nessuna variazione misurabile
  del prefill (circa 600 token/s con 6000 token).
* **Thread OpenMP in attesa attiva** (`OMP_WAIT_POLICY=ACTIVE`): peggiora, da 37,0 a 39–42 ms per token.
* **Memoria con prompt lunghi dopo uno corto** (CUDA graph già catturati, blocchi di prefill da 2048): con `--ctx 8192`
  e riserva 1,0 GB la GPU esaurisce la memoria; 1,25 GB passa con 0,15 GB di margine; 1,5 GB (predefinito) è sicuro.
  Anche con contesto 32768 la riserva di 1,0 GB non basta: per questo il predefinito è 1,5 GB.
* **Errori sui pesi della conversione dal GGUF** (verifica contro il modello convertito dall'originale): tensori
  non quantizzati (F32, BF16) identici; densi Q8_0 0,75%, Q6_K 2,2%, Q5_K 4,3%, Q4_K 7,6%; esperti `down` NVFP4 0,000
  (identici), IQ4_NL circa 8%; esperti `gate_up` IQ3_XXS 19%, IQ2_S 26%, IQ2_XXS 37% (correlazione 0,94–0,98).
* **Ricompressione MXFP8 → NVFP4** dei layer 20–23: errore relativo sui pesi 9,6% per matrice.

## Cosa non dicono questi numeri

* Una sola macchina, un solo modello, 8 prompt: sono indicazioni, non una valutazione statistica.
* La KL misura quanto una configurazione si discosta dal riferimento su testo generato dal riferimento, non la qualità
  nei compiti reali. In particolare non dice se il GGUF IQ3_XXS sia "peggiore" per l'uso che se ne fa.
* Il confronto con llama.cpp non è alla pari: formato dei pesi, quantizzazione e kernel sono diversi.
* La velocità dipende dalla banda della RAM: su una macchina con DDR4 in dual channel con XMP attivo i numeri
  salirebbero (non misurato).
