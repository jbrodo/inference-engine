"""Parti comuni degli script di benchmark: testi di prova, opzioni del motore, costruzione del motore.

I testi di prova sono diversi da quelli del corpus di calibrazione di `seppia profile`: misurare la velocità con gli
stessi testi del profilo darebbe risultati troppo ottimistici.
"""

from __future__ import annotations

import argparse
import os

HOME = os.path.expanduser("~")
DEFAULT_MODEL = os.path.join(HOME, "models", "inkling-seppia")

# gruppo -> prompt (chat a un solo turno). Stessi testi per Seppia e per llama.cpp.
PROMPTS = {
    "italiano": [
        "Come si prepara un risotto ai funghi? Elenca ingredienti e passaggi.",
        "Quali sono i pro e i contro di comprare un'auto elettrica per chi vive in provincia?",
        "Racconta in breve la storia di un guardiano del faro che trova una lettera in una bottiglia.",
    ],
    "inglese": [
        "How does a vaccine train the immune system? Explain it to a curious teenager.",
        "Give me a week-long study plan to learn the basics of personal budgeting.",
    ],
    "codice": [
        "Scrivi in Python una classe LRUCache con get e put in tempo costante, e spiega come funziona.",
        "Write a bash script that finds files larger than 100 MB under a directory and sorts them by size.",
        "Why does this JavaScript print 3 three times, and how do I fix it? "
        "for (var i = 0; i < 3; i++) { setTimeout(() => console.log(i), 0); }",
    ],
}
NEW_TOKENS = 200  # token generati per prompt

# prompt per il confronto di qualità (teacher forcing)
QUALITY_PROMPTS = [
    "Spiegami come funziona un motore a combustione interna.",
    "Write a Python function that merges two sorted lists, with tests.",
    "Quali sono le cause della Prima guerra mondiale? Rispondi in modo articolato.",
    "Explain how public-key cryptography works, step by step.",
]
QUALITY_TOKENS = 120


def add_engine_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--model", default=DEFAULT_MODEL, help="cartella del modello convertito")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--reserve", type=float, default=1.5, help="GB di VRAM lasciati liberi")
    ap.add_argument("--bf16-dense", action="store_true", help="pesi densi in bf16 invece che int8")
    ap.add_argument("--no-fuse", action="store_true", help="senza torch.compile nel decode")
    ap.add_argument("--profile", choices=("auto", "none"), default="auto",
                    help="auto: usa expert_profile.npz del modello se c'è; none: nessun profilo di routing")
    ap.add_argument("--threads", type=int, default=None)


def make_engine(a, **extra):
    from seppia.engine import Engine, EngineConfig

    kw = dict(model_dir=a.model, adaptive=False, verbose=False, max_ctx=a.ctx, vram_reserve_gb=a.reserve,
              dense_int8=not a.bf16_dense, fuse=not a.no_fuse, cpu_threads=a.threads)
    if a.profile == "none":
        kw["profile_path"] = "/nonexistent/none.npz"
    kw.update(extra)
    return Engine(EngineConfig(**kw))


def describe(a) -> str:
    return (f"modello {os.path.basename(a.model.rstrip('/'))}, ctx {a.ctx}, riserva {a.reserve} GB, "
            f"pesi densi {'bf16' if a.bf16_dense else 'int8'}, decode {'normale' if a.no_fuse else 'fuso'}, "
            f"profilo {a.profile}")
