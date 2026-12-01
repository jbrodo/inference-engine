"""Server HTTP compatibile con l'API OpenAI (chat/completions, completions, models), con streaming SSE.

Solo libreria standard. Una richiesta alla volta (una sola sequenza in GPU): le altre attendono in coda.
Funziona con Open WebUI, LibreChat, Continue, il client `openai`, ecc.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .sampling import SamplingParams

MODEL_NAME = "inkling-2-mini"


def _sp(body: dict) -> SamplingParams:
    return SamplingParams(
        temperature=float(body.get("temperature", 0.7)),
        top_p=float(body.get("top_p", 0.95)),
        top_k=int(body.get("top_k", 0) or 0),
        min_p=float(body.get("min_p", 0.0) or 0.0),
        repetition_penalty=float(body.get("repetition_penalty", 1.0) or 1.0),
        seed=body.get("seed"),
    )


def _content_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # formato a parti: si tiene solo il testo
        return "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return str(content or "")


def make_handler(engine, lock: threading.Lock):
    tok = engine.tokenizer

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # meno rumore
            pass

        def _json(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(data)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            if self.path.rstrip("/") in ("/v1/models", "/models"):
                return self._json(200, {"object": "list", "data": [
                    {"id": MODEL_NAME, "object": "model", "created": 0, "owned_by": "seppia"}]})
            if self.path.rstrip("/") in ("/health", ""):
                return self._json(200, {"status": "ok"})
            self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
            except (ValueError, json.JSONDecodeError):
                return self._json(400, {"error": {"message": "JSON non valido"}})
            path = self.path.rstrip("/")
            if path in ("/v1/chat/completions", "/chat/completions"):
                msgs = [{"role": m.get("role", "user"), "content": _content_text(m.get("content"))}
                        for m in body.get("messages", [])]
                prompt = engine.chat_ids(msgs)
                return self._generate(body, prompt, chat=True)
            if path in ("/v1/completions", "/completions"):
                p = body.get("prompt", "")
                prompt = tok.encode(p if isinstance(p, str) else p[0], add_special_tokens=False)
                return self._generate(body, prompt, chat=False)
            self._json(404, {"error": {"message": "not found"}})

        def _generate(self, body, prompt, chat: bool):
            max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 1024)
            stream = bool(body.get("stream", False))
            sp = _sp(body)
            stop_strs = body.get("stop") or []
            stop_strs = [stop_strs] if isinstance(stop_strs, str) else list(stop_strs)
            rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
            created = int(time.time())
            obj = "chat.completion.chunk" if stream and chat else ("chat.completion" if chat else "text_completion")

            def chunk(delta_text, finish=None):
                if chat:
                    delta = {"content": delta_text} if delta_text else {}
                    return {"id": rid, "object": obj, "created": created, "model": MODEL_NAME,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                return {"id": rid, "object": obj, "created": created, "model": MODEL_NAME,
                        "choices": [{"index": 0, "text": delta_text, "finish_reason": finish}]}

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Connection", "close")
                self.end_headers()
                if chat:
                    first = chunk("")
                    first["choices"][0]["delta"] = {"role": "assistant", "content": ""}
                    self._sse(first)

            state = {"ids": [], "text": "", "sent": 0, "stopped": False}

            def on_token(t):
                state["ids"].append(t)
                text = tok.decode(state["ids"], skip_special_tokens=True)
                for s in stop_strs:
                    i = text.find(s)
                    if i >= 0:
                        text = text[:i]
                        state["stopped"] = True
                state["text"] = text
                # non inviare caratteri multibyte a metà né un suffisso che potrebbe essere l'inizio di uno stop
                if state["stopped"]:
                    safe = len(text)
                else:
                    safe = len(text.rstrip("\ufffd"))
                    hold = max((k for s in stop_strs for k in range(1, len(s)) if text[:safe].endswith(s[:k])),
                               default=0)
                    safe -= hold
                if stream and safe > state["sent"]:
                    try:
                        self._sse(chunk(text[state["sent"] : safe]))
                    except (BrokenPipeError, ConnectionResetError):
                        return False
                    state["sent"] = safe
                return not state["stopped"]

            with lock:
                out, st = engine.generate(prompt, max_tokens, sp, on_token=on_token)
            finish = "stop" if (state["stopped"] or st["finish_reason"] == "stop") else "length"
            usage = {"prompt_tokens": st["prompt_tokens"], "completion_tokens": st["completion_tokens"],
                     "total_tokens": st["prompt_tokens"] + st["completion_tokens"]}
            print(f"[seppia] {st['prompt_tokens']} -> {st['completion_tokens']} token | prefill "
                  f"{st['prefill_tok_s']:.0f} t/s ({st['prefilled_tokens']} nuovi) | decode {st['decode_tok_s']:.1f} t/s")
            if stream:
                try:
                    if len(state["text"]) > state["sent"]:
                        self._sse(chunk(state["text"][state["sent"] :]))
                    last = chunk("", finish)
                    last["usage"] = usage
                    self._sse(last)
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            if chat:
                resp = {"id": rid, "object": "chat.completion", "created": created, "model": MODEL_NAME,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": state["text"]},
                                     "finish_reason": finish}], "usage": usage}
            else:
                resp = {"id": rid, "object": "text_completion", "created": created, "model": MODEL_NAME,
                        "choices": [{"index": 0, "text": state["text"], "finish_reason": finish}], "usage": usage}
            self._json(200, resp)

        def _sse(self, obj):
            self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")
            self.wfile.flush()

    return Handler


def serve(engine, host="127.0.0.1", port=8000):
    lock = threading.Lock()
    srv = ThreadingHTTPServer((host, port), make_handler(engine, lock))
    print(f"[seppia] API OpenAI su http://{host}:{port}/v1  (modello: {MODEL_NAME})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.close()
