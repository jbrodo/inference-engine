"""Server HTTP compatibile con l'API OpenAI (chat/completions, completions, models), con streaming SSE.

Solo libreria standard. Una richiesta alla volta (una sola sequenza in GPU): le altre attendono in coda.
Funziona con Open WebUI, LibreChat, Continue, il client `openai`, ecc.

Il ragionamento del modello viaggia nel campo `reasoning_content` (come in DeepSeek e vLLM), la risposta in `content`.

Sicurezza: il server non ha autenticazione, quindi per default
* una richiesta con un'intestazione `Origin` (cioè partita da una pagina web) viene rifiutata, a meno che l'origine
  sia stata consentita con `cors_origins`;
* se è in ascolto solo su localhost, l'intestazione `Host` deve essere un nome locale (difesa dal DNS rebinding),
  salvo i nomi aggiunti con `allowed_hosts`.
"""

from __future__ import annotations

import json
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .messages import OutputParser
from .sampling import SamplingParams

MODEL_NAME = "inkling-2-mini"
MAX_BODY = 32 << 20  # byte
LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1")


class ApiError(Exception):
    def __init__(self, status: int, message: str, kind: str = "invalid_request_error", code: str | None = None):
        super().__init__(message)
        self.status, self.message, self.kind, self.code = status, message, kind, code

    def body(self) -> dict:
        return {"error": {"message": self.message, "type": self.kind, "code": self.code}}


def _number(body: dict, key: str, default, cast):
    """Valore numerico opzionale: assente o `null` -> default; non numerico -> errore 400."""
    value = body.get(key)
    if value is None:
        return default
    try:
        return cast(value)
    except (TypeError, ValueError):
        raise ApiError(400, f"'{key}' non valido: {value!r}") from None


def _sp(body: dict) -> SamplingParams:
    temperature = _number(body, "temperature", 0.7, float)
    top_p = _number(body, "top_p", 0.95, float)
    if temperature < 0:
        raise ApiError(400, "'temperature' deve essere >= 0")
    if not 0 < top_p <= 1:
        raise ApiError(400, "'top_p' deve essere in (0, 1]")
    return SamplingParams(
        temperature=temperature,
        top_p=top_p,
        top_k=_number(body, "top_k", 0, int),
        min_p=_number(body, "min_p", 0.0, float),
        repetition_penalty=_number(body, "repetition_penalty", 1.0, float),
        seed=_number(body, "seed", None, int),
    )


def _content_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # formato a parti: si tiene solo il testo
        return "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return str(content or "")


def _messages(body: dict) -> list[dict]:
    raw = body.get("messages")
    if not isinstance(raw, list) or not raw or not all(isinstance(m, dict) for m in raw):
        raise ApiError(400, "'messages' deve essere un elenco non vuoto di messaggi")
    out = []
    for m in raw:
        role = m.get("role", "user")
        msg = {"role": "system" if role == "developer" else role, "content": _content_text(m.get("content"))}
        reasoning = m.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning:
            msg["reasoning_content"] = reasoning
        out.append(msg)
    return out


def _completion_prompt(tok, body: dict) -> list[int]:
    p = body.get("prompt", "")
    if isinstance(p, list) and len(p) == 1:
        p = p[0]
    if isinstance(p, str):
        return tok.encode(p, add_special_tokens=False)
    if isinstance(p, list) and p and all(isinstance(i, int) for i in p):
        return list(p)  # già tokenizzato
    raise ApiError(400, "'prompt' deve essere una stringa, un elenco di token o un elenco con una sola stringa")


def _safe_length(text: str, stops: list[str]) -> int:
    """Quanti caratteri si possono già inviare: niente carattere multibyte a metà né un suffisso che potrebbe
    essere l'inizio di una stringa di stop."""
    n = len(text.rstrip("�"))
    hold = max((k for s in stops for k in range(1, len(s)) if text[:n].endswith(s[:k])), default=0)
    return n - hold


def make_handler(engine, lock: threading.Lock, cors_origins=(), allowed_hosts=(), loopback_only=False):
    tok = engine.tokenizer
    cors = set(cors_origins)
    hosts = set(LOOPBACK_HOSTS) | set(allowed_hosts)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # meno rumore
            pass

        # -- controlli di accesso ----------------------------------------------------------------------------
        def _allowed(self) -> bool:
            if loopback_only:
                host = self.headers.get("Host", "")
                name = host[1:].split("]")[0] if host.startswith("[") else host.rsplit(":", 1)[0]
                if host and name not in hosts:
                    self._json(403, ApiError(403, f"Host non consentito: {host}", "forbidden").body())
                    return False
            origin = self.headers.get("Origin")
            if origin is not None and origin not in cors and "*" not in cors:
                self._json(403, ApiError(403, f"Origin non consentita: {origin}. Usa --cors-origin per consentirla.",
                                         "forbidden").body())
                return False
            return True

        def _cors_headers(self):
            origin = self.headers.get("Origin")
            if origin is not None:  # arrivati qui l'origine è consentita
                self.send_header("Access-Control-Allow-Origin", "*" if "*" in cors else origin)
                self.send_header("Vary", "Origin")

        # -- risposte ---------------------------------------------------------------------------------------
        def _json(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self._cors_headers()
            self.end_headers()
            self.wfile.write(data)

        def do_OPTIONS(self):
            if not self._allowed():
                return
            self.send_response(204)
            self._cors_headers()
            self.send_header("Access-Control-Allow-Headers", "content-type, authorization")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            if not self._allowed():
                return
            if self.path.rstrip("/") in ("/v1/models", "/models"):
                return self._json(200, {"object": "list", "data": [
                    {"id": MODEL_NAME, "object": "model", "created": 0, "owned_by": "seppia"}]})
            if self.path.rstrip("/") in ("/health", ""):
                return self._json(200, {"status": "ok"})
            self._json(404, ApiError(404, "not found", "not_found_error").body())

        def do_POST(self):
            if not self._allowed():
                return
            try:
                self._post()
            except ApiError as e:
                self._json(e.status, e.body())
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:  # noqa: BLE001 - l'errore va comunque restituito al client
                traceback.print_exc(file=sys.stderr)
                try:
                    self._json(500, ApiError(500, f"{type(e).__name__}: {e}", "server_error").body())
                except (BrokenPipeError, ConnectionResetError):
                    pass

        def _post(self):
            try:
                n = int(self.headers.get("Content-Length", 0))
            except ValueError:
                raise ApiError(400, "Content-Length non valido") from None
            if n > MAX_BODY:
                raise ApiError(413, "richiesta troppo grande")
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except (ValueError, UnicodeDecodeError):
                raise ApiError(400, "JSON non valido") from None
            if not isinstance(body, dict):
                raise ApiError(400, "il corpo deve essere un oggetto JSON")
            path = self.path.rstrip("/")
            if path in ("/v1/chat/completions", "/chat/completions"):
                try:
                    prompt = engine.chat_ids(_messages(body))
                except ApiError:
                    raise
                except Exception as e:  # noqa: BLE001 - messaggi che il template non accetta
                    raise ApiError(400, f"messaggi non validi: {e}") from None
                return self._generate(body, prompt, chat=True)
            if path in ("/v1/completions", "/completions"):
                return self._generate(body, _completion_prompt(tok, body), chat=False)
            raise ApiError(404, "not found", "not_found_error")

        # -- generazione ------------------------------------------------------------------------------------
        def _generate(self, body, prompt, chat: bool):
            max_tokens = _number(body, "max_tokens", None, int) or _number(body, "max_completion_tokens", None, int) \
                or 1024
            if max_tokens <= 0:
                raise ApiError(400, "'max_tokens' deve essere positivo")
            sp = _sp(body)
            limit = getattr(engine, "max_ctx", None)
            if limit is not None and len(prompt) > limit:
                raise ApiError(400, f"il prompt ha {len(prompt)} token ma il contesto massimo è {limit} "
                                    f"(avvia il server con --ctx più grande)", code="context_length_exceeded")
            stream = bool(body.get("stream", False))
            stops = body.get("stop") or []
            stops = [s for s in ([stops] if isinstance(stops, str) else list(stops)) if isinstance(s, str) and s]
            rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
            created = int(time.time())
            obj = "chat.completion.chunk" if stream and chat else ("chat.completion" if chat else "text_completion")

            def chunk(field, text, finish=None):
                if chat:
                    delta = {field: text} if text else {}
                    return {"id": rid, "object": obj, "created": created, "model": MODEL_NAME,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                return {"id": rid, "object": obj, "created": created, "model": MODEL_NAME,
                        "choices": [{"index": 0, "text": text, "finish_reason": finish}]}

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self._cors_headers()
                self.send_header("Connection", "close")
                self.end_headers()
                if chat:
                    first = chunk("content", "")
                    first["choices"][0]["delta"] = {"role": "assistant", "content": ""}
                    self._sse(first)

            parser = OutputParser(tok, separate=chat)
            state = {"reasoning": "", "content": "", "sent": {"reasoning": 0, "content": 0}, "stopped": False}

            def emit(upto: dict):
                for field in ("reasoning", "content"):
                    text, sent = state[field], state["sent"][field]
                    if upto[field] > sent:
                        self._sse(chunk("reasoning_content" if field == "reasoning" else "content",
                                        text[sent : upto[field]]))
                        state["sent"][field] = upto[field]

            def on_token(t):
                parser.feed(t)
                reasoning, content = parser.texts()
                for s in stops:
                    i = content.find(s)
                    if i >= 0:
                        content = content[:i]
                        state["stopped"] = True
                state["reasoning"], state["content"] = reasoning, content
                if stream:
                    try:
                        emit({"reasoning": _safe_length(reasoning, []),
                              "content": len(content) if state["stopped"] else _safe_length(content, stops)})
                    except (BrokenPipeError, ConnectionResetError):
                        return False
                return not state["stopped"]

            try:
                with lock:
                    out, st = engine.generate(prompt, max_tokens, sp, on_token=on_token)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc(file=sys.stderr)
                err = ApiError(500, f"{type(e).__name__}: {e}", "server_error")
                if not stream:
                    raise err from e
                try:  # l'intestazione 200 è già partita: l'errore viaggia come evento
                    self.wfile.write(b"data: " + json.dumps(err.body()).encode() + b"\n\ndata: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            finish = "stop" if (state["stopped"] or st["finish_reason"] == "stop") else "length"
            usage = {"prompt_tokens": st["prompt_tokens"], "completion_tokens": st["completion_tokens"],
                     "total_tokens": st["prompt_tokens"] + st["completion_tokens"]}
            print(f"[seppia] {st['prompt_tokens']} -> {st['completion_tokens']} token | prefill "
                  f"{st['prefill_tok_s']:.0f} t/s ({st['prefilled_tokens']} nuovi) | decode {st['decode_tok_s']:.1f} t/s")
            if stream:
                try:
                    emit({f: len(state[f]) for f in ("reasoning", "content")})
                    last = chunk("content", "", finish)
                    last["usage"] = usage
                    self._sse(last)
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            if chat:
                message = {"role": "assistant", "content": state["content"]}
                if state["reasoning"]:
                    message["reasoning_content"] = state["reasoning"]
                resp = {"id": rid, "object": "chat.completion", "created": created, "model": MODEL_NAME,
                        "choices": [{"index": 0, "message": message, "finish_reason": finish}], "usage": usage}
            else:
                resp = {"id": rid, "object": "text_completion", "created": created, "model": MODEL_NAME,
                        "choices": [{"index": 0, "text": state["content"], "finish_reason": finish}], "usage": usage}
            self._json(200, resp)

        def _sse(self, obj):
            self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")
            self.wfile.flush()

    return Handler


def serve(engine, host="127.0.0.1", port=8000, cors_origins=(), allowed_hosts=()):
    lock = threading.Lock()
    loopback_only = host in LOOPBACK_HOSTS
    srv = ThreadingHTTPServer((host, port), make_handler(engine, lock, cors_origins, allowed_hosts, loopback_only))
    print(f"[seppia] API OpenAI su http://{host}:{port}/v1  (modello: {MODEL_NAME})")
    if not loopback_only:
        print("[seppia] ATTENZIONE: il server non ha autenticazione e ascolta su una rete: chiunque la raggiunga può "
              "usare il modello")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.close()
