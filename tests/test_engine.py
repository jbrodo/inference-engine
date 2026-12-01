"""Motore completo su CPU: generazione greedy identica a transformers, riuso del prefisso tra turni."""

import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(__file__))
import test_model as TM  # noqa: E402

from seppia.engine import Engine, EngineConfig  # noqa: E402
from seppia.sampling import SamplingParams  # noqa: E402


def hf_greedy(hf, prompt, n):
    ids = torch.tensor(prompt)[None]
    out = []
    with torch.no_grad():
        for _ in range(n):
            nxt = int(hf(input_ids=ids, use_cache=False).logits[0, -1].argmax())
            out.append(nxt)
            ids = torch.cat([ids, torch.tensor([[nxt]])], dim=1)
    return out


def test_engine():
    torch.manual_seed(4)
    with tempfile.TemporaryDirectory() as tmp:
        hf, _, store = TM.build(tmp)
        half = sum(l.record_bytes for l in store.layouts) * store.num_experts // 2 / 1e9
        eng = Engine(EngineConfig(os.path.join(tmp, "sp"), device="cpu", max_ctx=128, prefill_chunk=16,
                                  expert_vram_gb=half, verbose=False))
        print(eng.report())
        assert eng.max_ctx == 128
        greedy = SamplingParams(temperature=0)
        prompt = torch.randint(0, 290, (37,)).tolist()
        out, st = eng.generate(prompt, 12, greedy, stop_ids=set())
        ref = hf_greedy(hf, prompt, 12)
        print("seppia:", out)
        print("hf    :", ref)
        assert out == ref
        # secondo turno: estende la conversazione -> riusa la cache (prefill solo dei token nuovi)
        prompt2 = prompt + out + torch.randint(0, 290, (5,)).tolist()
        out2, st2 = eng.generate(prompt2, 6, greedy, stop_ids=set())
        assert st2["prefilled_tokens"] == len(prompt2) - len(prompt) - len(out) + 1, st2
        assert out2 == hf_greedy(hf, prompt2, 6)
        # prompt diverso -> reset
        prompt3 = torch.randint(0, 290, (20,)).tolist()
        out3, st3 = eng.generate(prompt3, 6, greedy, stop_ids=set())
        assert st3["prefilled_tokens"] == 20 and out3 == hf_greedy(hf, prompt3, 6)
        print("riuso prefisso:", st2["prefilled_tokens"], "token invece di", len(prompt2))
        # errore a metà prefill (dal secondo blocco): la cache va azzerata e il tentativo successivo dare lo stesso esito
        eng.reset()
        run, calls = eng.experts.run, [0]
        per_forward = len(eng.cfg.schedule())

        def failing_run(*a):
            calls[0] += 1
            if calls[0] == per_forward + 5:
                raise RuntimeError("errore simulato")
            return run(*a)

        eng.experts.run = failing_run
        try:
            eng.generate(prompt, 12, greedy, stop_ids=set())
            raise AssertionError("l'errore simulato non si è propagato")
        except RuntimeError as ex:
            assert str(ex) == "errore simulato", ex
        eng.experts.run = run
        assert eng.session.pos == 0 and eng.tokens == [] and eng.pending == []
        assert eng.generate(prompt, 12, greedy, stop_ids=set())[0] == out
        # ripianificazione dal routing osservato: stessi slot per formato, stesso risultato
        moved = eng.replan()
        eng.reset()
        assert eng.generate(prompt3, 6, greedy, stop_ids=set())[0] == out3
        eng.save_profile(os.path.join(tmp, "p.npz"))
        print("ripianificazione:", moved, "byte copiati; profilo salvato")


if __name__ == "__main__":
    test_engine()
    print("OK")
