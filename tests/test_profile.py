"""Profili di routing, scelta degli esperti in VRAM e separazione del ragionamento (senza modello né GPU)."""

import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_server import END, START, TEXT, THINK, MarkerTok, FakeTok  # noqa: E402

from seppia.engine import PROFILE_HALF_LIFE, merge_counts  # noqa: E402
from seppia.messages import OutputParser, split_output  # noqa: E402
from seppia.moe import choose_experts  # noqa: E402


def test_merge_counts():
    session = np.full((2, 4), 10, dtype=np.int64)
    assert merge_counts(None, session).dtype == np.float64
    base = np.full((2, 4), 100.0)
    assert np.array_equal(merge_counts(base, np.zeros((2, 4), dtype=np.int64)), base)  # sessione vuota: invariato
    # dopo un tempo di dimezzamento il vecchio profilo pesa la metà
    big = np.zeros((2, 4), dtype=np.int64)
    big[0, 0] = PROFILE_HALF_LIFE
    merged = merge_counts(base, big)
    assert merged[1, 1] == 50.0 and merged[0, 0] == 50.0 + PROFILE_HALF_LIFE
    # ripetere sessioni brevi non fa crescere il profilo senza limite
    counts = base
    for _ in range(200):
        counts = merge_counts(counts, np.full((2, 4), 100_000, dtype=np.int64))
    assert counts.max() < 40 * PROFILE_HALF_LIFE / 8 and counts.max() > 0


def layouts(fmts_bytes):
    return [SimpleNamespace(fmt=f, record_bytes=b) for f, b in fmts_bytes]


def test_choose_experts_prefers_benefit_per_byte():
    cfg = SimpleNamespace(num_hidden_layers=2, loop_layer_index_start=2, loop_layer_index_end=2, loop_num_passes=3)
    # un esperto MXFP8 costa quasi il doppio in byte ma sulla CPU solo 1,5 volte
    store = SimpleNamespace(num_layers=2, num_experts=8, layouts=layouts([("nvfp4", 4_500_000), ("mxfp8", 8_200_000)]))
    chosen, cap = choose_experts(cfg, store, 8 * 4_500_000)
    assert cap == {"nvfp4": 8}, cap  # tutti e otto gli NVFP4 prima di qualunque MXFP8
    # con più spazio entrano anche gli MXFP8
    chosen, cap = choose_experts(cfg, store, 8 * 4_500_000 + 3 * 8_200_000)
    assert cap == {"nvfp4": 8, "mxfp8": 3}, cap


def test_parser_separates_reasoning_and_answer():
    tok = MarkerTok()
    enc = lambda s: [ord(c) for c in s]  # noqa: E731
    out = [START, THINK, *enc("penso"), END, START, TEXT, *enc("ecco"), END]
    assert split_output(tok, out) == ("penso", "ecco")
    assert split_output(tok, out[:5]) == ("pen", "")  # a metà ragionamento
    assert split_output(tok, [START, THINK, *enc("solo ragionamento")]) == ("solo ragionamento", "")
    # più messaggi di risposta si concatenano
    assert split_output(tok, [TEXT, *enc("a"), END, TEXT, *enc("b"), END])[1] == "ab"
    # senza marcatori nel tokenizer, o con separate=False, tutto è risposta
    assert split_output(FakeTok(), enc("ciao")) == ("", "ciao")
    p = OutputParser(tok, separate=False)
    for t in out:
        p.feed(t)
    assert p.texts()[0] == ""


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("OK")
