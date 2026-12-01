"""Riga di comando: seppia {convert, chat, run, serve, bench, profile, selftest}."""

from __future__ import annotations

import argparse
import sys


def _engine_args(p):
    p.add_argument("model", help="cartella convertita (output di `seppia convert`)")
    p.add_argument("--ctx", type=int, default=32768, help="contesto massimo in token (KV cache preallocata)")
    p.add_argument("--vram-reserve", type=float, default=1.0, help="GB di VRAM lasciati liberi (default 1.0)")
    p.add_argument("--expert-vram", type=float, default=None, help="GB di VRAM per gli esperti (default: auto)")
    p.add_argument("--threads", type=int, default=None, help="thread CPU per gli esperti (default: core fisici)")
    p.add_argument("--no-graphs", action="store_true", help="disattiva i CUDA graph nel decode")
    p.add_argument("--prefill-chunk", type=int, default=2048)
    p.add_argument("--stream-min", type=int, default=4, help="token minimi per streamare un esperto in prefill")
    p.add_argument("--cpu-int8", action="store_true", help="kernel CPU int8 (più veloce su CPU lente, ~1%% errore)")
    p.add_argument("--no-pin", action="store_true", help="non usare memoria pinned per gli esperti")
    p.add_argument("--no-adaptive", action="store_true", help="non ripianificare gli esperti in VRAM")
    p.add_argument("--device", default="cuda")


def _engine(a):
    from .engine import Engine, EngineConfig

    return Engine(EngineConfig(
        model_dir=a.model, device=a.device, max_ctx=a.ctx, vram_reserve_gb=a.vram_reserve,
        expert_vram_gb=a.expert_vram, cpu_threads=a.threads, cuda_graphs=not a.no_graphs,
        prefill_chunk=a.prefill_chunk, stream_min_tokens=a.stream_min, cpu_precise=not a.cpu_int8,
        pin_experts=not a.no_pin, adaptive=not a.no_adaptive,
    ))


def _sampling(p):
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--min-p", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=2048)


def _sp(a):
    from .sampling import SamplingParams

    return SamplingParams(temperature=a.temperature, top_p=a.top_p, top_k=a.top_k, min_p=a.min_p)


def _stream_printer(engine):
    tok = engine.tokenizer
    state = {"ids": [], "n": 0}

    def on_token(t):
        state["ids"].append(t)
        text = tok.decode(state["ids"], skip_special_tokens=True)
        safe = len(text.rstrip("\ufffd"))
        if safe > state["n"]:
            sys.stdout.write(text[state["n"] : safe])
            sys.stdout.flush()
            state["n"] = safe

    return on_token


def main(argv=None):
    ap = argparse.ArgumentParser(prog="seppia", description="Inference engine per Inkling 2 Mini su GPU consumer")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("convert", help="converte il checkpoint HF nel formato Seppia")
    p.add_argument("hf_dir")
    p.add_argument("out_dir")

    p = sub.add_parser("chat", help="chat interattiva nel terminale")
    _engine_args(p)
    _sampling(p)
    p.add_argument("--system", default=None)

    p = sub.add_parser("run", help="una sola risposta")
    _engine_args(p)
    _sampling(p)
    p.add_argument("prompt")

    p = sub.add_parser("serve", help="server API compatibile OpenAI")
    _engine_args(p)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)

    p = sub.add_parser("bench", help="misura prefill e decode")
    _engine_args(p)
    p.add_argument("--prompt-len", type=int, default=512)
    p.add_argument("--gen-len", type=int, default=128)

    p = sub.add_parser("profile", help="profila il routing e sceglie gli esperti da tenere in VRAM")
    _engine_args(p)
    p.add_argument("--file", default=None, help="file di testo, un prompt per paragrafo (default: corpus interno)")

    p = sub.add_parser("selftest", help="verifica i kernel CUDA/CPU (e il modello, se indicato)")
    p.add_argument("model", nargs="?", default=None)

    a = ap.parse_args(argv)

    if a.cmd == "convert":
        from .convert import convert

        return convert(a.hf_dir, a.out_dir)
    if a.cmd == "selftest":
        from .tools import selftest

        return 0 if selftest(a.model) else 1

    eng = _engine(a)
    try:
        if a.cmd == "serve":
            from .server import serve

            serve(eng, a.host, a.port)
        elif a.cmd == "bench":
            from .tools import bench

            bench(eng, a.prompt_len, a.gen_len)
        elif a.cmd == "profile":
            from .tools import profile

            texts = None
            if a.file:
                with open(a.file, encoding="utf-8") as f:
                    texts = [t.strip() for t in f.read().split("\n\n") if t.strip()]
            profile(eng, texts)
        elif a.cmd == "run":
            ids = eng.chat_ids([{"role": "user", "content": a.prompt}])
            _, st = eng.generate(ids, a.max_tokens, _sp(a), on_token=_stream_printer(eng))
            print(f"\n\n[{st['completion_tokens']} token, prefill {st['prefill_tok_s']:.0f} t/s, "
                  f"decode {st['decode_tok_s']:.1f} t/s]")
        elif a.cmd == "chat":
            msgs = [{"role": "system", "content": a.system}] if a.system else []
            print("Chat con Inkling 2 Mini. /reset per ricominciare, /exit per uscire.\n")
            while True:
                try:
                    user = input("\033[1mtu>\033[0m ")
                except (EOFError, KeyboardInterrupt):
                    break
                if user.strip() in ("/exit", "/quit"):
                    break
                if user.strip() == "/reset":
                    msgs = msgs[:1] if a.system else []
                    eng.reset()
                    continue
                msgs.append({"role": "user", "content": user})
                sys.stdout.write("\033[1minkling>\033[0m ")
                out, st = eng.generate(eng.chat_ids(msgs), a.max_tokens, _sp(a), on_token=_stream_printer(eng))
                msgs.append({"role": "assistant", "content": eng.tokenizer.decode(out, skip_special_tokens=True)})
                print(f"\n\033[2m[{st['completion_tokens']} token | prefill {st['prefilled_tokens']} token "
                      f"{st['prefill_tok_s']:.0f} t/s | decode {st['decode_tok_s']:.1f} t/s]\033[0m\n")
    finally:
        eng.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
