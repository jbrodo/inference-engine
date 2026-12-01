"""Riga di comando: seppia {convert, chat, run, serve, bench, profile, selftest}."""

from __future__ import annotations

import argparse
import sys


def _engine_args(p):
    p.add_argument("model", help="cartella convertita (output di `seppia convert`)")
    p.add_argument("--ctx", type=int, default=32768, help="contesto massimo in token (KV cache preallocata)")
    p.add_argument("--vram-reserve", type=float, default=1.5, help="GB di VRAM lasciati liberi (default 1.5)")
    p.add_argument("--expert-vram", type=float, default=None, help="GB di VRAM per gli esperti (default: auto)")
    p.add_argument("--threads", type=int, default=None, help="thread CPU per gli esperti (default: core fisici)")
    p.add_argument("--no-graphs", action="store_true", help="disattiva i CUDA graph nel decode")
    p.add_argument("--bf16-dense", action="store_true",
                   help="pesi densi in bf16 invece che int8 (più VRAM usata e decode più lento, qualità un po' più alta)")
    p.add_argument("--no-fuse", action="store_true", help="disattiva la fusione dei kernel (torch.compile) nel decode")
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
        expert_vram_gb=a.expert_vram, cpu_threads=a.threads, cuda_graphs=not a.no_graphs, fuse=not a.no_fuse, dense_int8=not a.bf16_dense,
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
    """Callback che stampa il ragionamento (in grigio, solo su un terminale) e poi la risposta.

    `on_token.parser.texts()` dà (ragionamento, risposta) completi a fine generazione."""
    from .messages import OutputParser

    parser = OutputParser(engine.tokenizer)
    show_reasoning = sys.stdout.isatty()
    sent = {"reasoning": 0, "content": 0}

    def on_token(t):
        parser.feed(t)
        reasoning, content = parser.texts()
        r_end, c_end = len(reasoning.rstrip("\ufffd")), len(content.rstrip("\ufffd"))
        if show_reasoning and r_end > sent["reasoning"]:
            sys.stdout.write("\033[2m" + reasoning[sent["reasoning"] : r_end] + "\033[0m")
            sent["reasoning"] = r_end
        if c_end > sent["content"]:
            if sent["content"] == 0 and sent["reasoning"]:
                sys.stdout.write("\n\n")
            sys.stdout.write(content[sent["content"] : c_end])
            sent["content"] = c_end
        sys.stdout.flush()

    on_token.parser = parser
    return on_token


def _check_fits(eng, ids) -> str | None:
    if len(ids) >= eng.max_ctx:
        return (f"la conversazione ({len(ids)} token) riempie il contesto ({eng.max_ctx} token): "
                "accorciala, usa /reset oppure avvia con --ctx più grande")
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(prog="seppia", description="Inference engine per Inkling 2 Mini su GPU consumer")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("convert", help="converte il checkpoint HF nel formato Seppia")
    p.add_argument("hf_dir")
    p.add_argument("out_dir")

    p = sub.add_parser("convert-gguf", help="converte un GGUF di Inkling 2 Mini (llama.cpp) nel formato Seppia")
    p.add_argument("gguf")
    p.add_argument("out_dir")
    p.add_argument("--tokenizer-dir", required=True, help="cartella del modello originale (tokenizer e chat template)")

    p = sub.add_parser("requant", help="copia un modello convertito ricomprimendo in NVFP4 gli esperti MXFP8")
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--layers", default=None, help="elenco di layer (es. 20,21,22,23); default: tutti quelli MXFP8")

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
    p.add_argument("--cors-origin", action="append", default=[], metavar="ORIGINE",
                   help="consente le richieste da una pagina web di questa origine (es. http://localhost:3000); "
                        "ripetibile. Senza, le richieste con intestazione Origin sono rifiutate")
    p.add_argument("--allow-host", action="append", default=[], metavar="NOME",
                   help="nome Host aggiuntivo accettato quando il server ascolta solo su localhost; ripetibile")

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
    if a.cmd == "convert-gguf":
        from .gguf_convert import convert_gguf

        convert_gguf(a.gguf, a.out_dir, a.tokenizer_dir)
        return 0
    if a.cmd == "requant":
        from .requant import requant

        requant(a.src, a.dst, {int(x) for x in a.layers.split(",")} if a.layers else None)
        return 0
    if a.cmd == "selftest":
        from .tools import selftest

        return 0 if selftest(a.model) else 1

    eng = _engine(a)
    try:
        if a.cmd == "serve":
            from .server import serve

            serve(eng, a.host, a.port, a.cors_origin, a.allow_host)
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
            if (problem := _check_fits(eng, ids)):
                raise SystemExit(f"seppia: {problem}")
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
                ids = eng.chat_ids(msgs)
                if (problem := _check_fits(eng, ids)):
                    print(f"\033[31m{problem}\033[0m\n")
                    msgs.pop()  # il messaggio non è entrato: la conversazione resta quella di prima
                    continue
                sys.stdout.write("\033[1minkling>\033[0m ")
                printer = _stream_printer(eng)
                try:
                    out, st = eng.generate(ids, a.max_tokens, _sp(a), on_token=printer)
                except (KeyboardInterrupt, ValueError) as e:
                    # il motore ha già azzerato la cache: la conversazione riparte da qui con un nuovo prefill
                    print(f"\n\033[31m[{'interrotto' if isinstance(e, KeyboardInterrupt) else e}]\033[0m\n")
                    msgs.pop()
                    continue
                reasoning, answer = printer.parser.texts()
                reply = {"role": "assistant", "content": answer}
                if reasoning:
                    reply["reasoning_content"] = reasoning
                msgs.append(reply)
                print(f"\n\033[2m[{st['completion_tokens']} token | prefill {st['prefilled_tokens']} token "
                      f"{st['prefill_tok_s']:.0f} t/s | decode {st['decode_tok_s']:.1f} t/s]\033[0m\n")
    finally:
        eng.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
