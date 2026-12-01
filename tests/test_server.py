"""Server OpenAI con un motore finto (niente GPU né modello)."""

import json
import os
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from seppia.server import make_handler  # noqa: E402

THINK, TEXT, END, START = 1001, 1002, 1003, 1004
MARKERS = {"<|content_thinking|>": THINK, "<|content_text|>": TEXT, "<|end_message|>": END, "<|message_model|>": START}


class FakeTok:
    def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=True):
        return [ord(c) for c in msgs[-1]["content"]]

    def encode(self, s, add_special_tokens=False):
        return [ord(c) for c in s]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids if i < 1000)


class MarkerTok(FakeTok):
    """Come il tokenizer vero: conosce i marcatori dei messaggi."""

    unk_token_id = None

    def convert_tokens_to_ids(self, name):
        return MARKERS.get(name)


class FakeEngine:
    tokenizer = FakeTok()
    max_ctx = 64

    def __init__(self, reply=None, fail=False):
        self.reply = reply if reply is not None else [ord(c) for c in "Ciao! è un test. FINE altro"]
        self.fail = fail
        self.last_sp = None

    def chat_ids(self, msgs):
        if not msgs[-1]["content"]:
            raise ValueError("messaggio vuoto non accettato dal template")
        return self.tokenizer.apply_chat_template(msgs)

    def generate(self, prompt, n, sp, on_token=None):
        self.last_sp = sp
        if self.fail:
            raise RuntimeError("guasto simulato")
        out = []
        for t in self.reply[:n]:
            out.append(t)
            if on_token and on_token(t) is False:
                break
        return out, {"prompt_tokens": len(prompt), "completion_tokens": len(out), "prefill_tok_s": 1,
                     "decode_tok_s": 1, "prefilled_tokens": len(prompt), "finish_reason": "length"}

    def close(self):
        pass


class Server:
    def __init__(self, engine, **kw):
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine, threading.Lock(), **kw))
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def request(self, body=None, path="/v1/chat/completions", headers=None, raw=None):
        data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data,
                                     {"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, r.read().decode(), r.headers
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode(), e.headers

    def close(self):
        self.srv.shutdown()


def chat(text="hi", **extra):
    return {"messages": [{"role": "user", "content": text}], **extra}


def sse_events(text):
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {")]


def test_chat_and_stream():
    s = Server(FakeEngine())
    status, body, _ = s.request(chat(stop=[" FINE"]))
    assert status == 200 and json.loads(body)["choices"][0]["message"]["content"] == "Ciao! è un test."
    _, sse, _ = s.request(chat(stream=True, stop=" FINE"))
    parts = sse_events(sse)
    text = "".join(p["choices"][0]["delta"].get("content", "") for p in parts)
    assert text == "Ciao! è un test." and sse.strip().endswith("[DONE]"), text
    assert parts[-1]["choices"][0]["finish_reason"] == "stop"
    models = json.loads(s.request(path="/v1/models")[1])
    assert models["data"][0]["id"] == "inkling-2-mini"
    s.close()


def test_null_and_invalid_parameters():
    eng = FakeEngine()
    s = Server(eng)
    # i client OpenAI mandano spesso `null` per i parametri non usati
    status, _, _ = s.request(chat(temperature=None, top_p=None, top_k=None, min_p=None, seed=None, max_tokens=None,
                                  stop=None, repetition_penalty=None))
    assert status == 200 and eng.last_sp.temperature == 0.7 and eng.last_sp.top_p == 0.95
    for bad in (chat(temperature="caldo"), chat(top_p=0), chat(temperature=-1), chat(max_tokens=-5), {"messages": []},
                {"nessun": "messaggio"}, {"messages": ["ciao"]}, chat("")):
        status, body, _ = s.request(bad)
        assert status == 400 and "error" in json.loads(body), (bad, status, body)
    assert s.request(raw=b"{non json")[0] == 400
    assert s.request(raw=b"[1, 2]")[0] == 400
    assert s.request(chat(), path="/v1/nonesiste")[0] == 404
    s.close()


def test_completions_prompt_forms():
    s = Server(FakeEngine())
    for prompt in ("ciao", ["ciao"], [104, 105]):
        assert s.request({"prompt": prompt}, path="/v1/completions")[0] == 200, prompt
    for prompt in (["uno", "due"], [], 7, [1, "a"]):
        assert s.request({"prompt": prompt}, path="/v1/completions")[0] == 400, prompt
    s.close()


def test_context_too_long():
    s = Server(FakeEngine())
    status, body, _ = s.request(chat("x" * 100))
    err = json.loads(body)["error"]
    assert status == 400 and err["code"] == "context_length_exceeded" and "100" in err["message"], body
    assert s.request(chat("x" * 64))[0] == 200  # esattamente al limite: il motore gestisce il resto
    s.close()


def test_generation_errors_reach_the_client():
    s = Server(FakeEngine(fail=True))
    status, body, _ = s.request(chat())
    assert status == 500 and "guasto simulato" in json.loads(body)["error"]["message"]
    status, sse, _ = s.request(chat(stream=True))  # l'intestazione 200 è già partita: errore come evento
    assert status == 200 and "guasto simulato" in sse and sse.strip().endswith("[DONE]")
    # il server resta in piedi
    assert s.request(path="/health")[0] == 200
    s.close()


def test_web_pages_cannot_use_the_server():
    s = Server(FakeEngine(), loopback_only=True)
    evil = {"Origin": "http://sito-qualunque.example"}
    assert s.request(chat(), headers=evil)[0] == 403
    assert s.request(path="/v1/models", headers=evil)[0] == 403
    assert s.request(headers=evil, path="/v1/chat/completions", raw=b"")[0] == 403
    assert s.request(chat(), headers={"Host": "attaccante.example"})[0] == 403  # DNS rebinding
    status, _, h = s.request(chat())  # client normale, senza Origin
    assert status == 200 and h.get("Access-Control-Allow-Origin") is None
    s.close()

    s = Server(FakeEngine(), cors_origins=["http://localhost:3000"], allowed_hosts=["miohost"], loopback_only=True)
    ok = {"Origin": "http://localhost:3000"}
    status, _, h = s.request(chat(), headers=ok)
    assert status == 200 and h["Access-Control-Allow-Origin"] == "http://localhost:3000"
    assert s.request(chat(), headers=evil)[0] == 403
    assert s.request(chat(), headers={"Host": "miohost:8000"})[0] == 200
    s.close()


def test_reasoning_is_separated():
    reply = [START, THINK] + [ord(c) for c in "pensiero"] + [END, START, TEXT] + [ord(c) for c in "risposta"] + [END]
    eng = FakeEngine(reply)
    eng.tokenizer = MarkerTok()
    s = Server(eng)
    msg = json.loads(s.request(chat())[1])["choices"][0]["message"]
    assert msg["content"] == "risposta" and msg["reasoning_content"] == "pensiero", msg
    _, sse, _ = s.request(chat(stream=True))
    deltas = [p["choices"][0]["delta"] for p in sse_events(sse)]
    assert "".join(d.get("reasoning_content", "") for d in deltas) == "pensiero"
    assert "".join(d.get("content", "") for d in deltas) == "risposta"
    first_content = next(i for i, d in enumerate(deltas) if d.get("content"))
    assert all("reasoning_content" not in d for d in deltas[first_content:])  # prima il ragionamento, poi la risposta
    # lo stop vale solo per la risposta
    msg = json.loads(s.request(chat(stop=["pensiero", "sposta"]))[1])["choices"][0]
    assert msg["message"]["content"] == "ri" and msg["message"]["reasoning_content"] == "pensiero"
    # la cronologia con il ragionamento arriva al motore senza errori
    history = {"messages": [{"role": "user", "content": "a"},
                            {"role": "assistant", "content": "b", "reasoning_content": "c"},
                            {"role": "user", "content": "d"}]}
    assert s.request(history)[0] == 200
    s.close()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("OK")
