"""Server OpenAI con un motore finto (niente GPU né modello)."""

import json
import os
import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from seppia.server import make_handler  # noqa: E402


class FakeTok:
    def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=True):
        return [ord(c) for c in msgs[-1]["content"]]

    def encode(self, s, add_special_tokens=False):
        return [ord(c) for c in s]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids)


class FakeEngine:
    tokenizer = FakeTok()

    def chat_ids(self, msgs):
        return self.tokenizer.apply_chat_template(msgs)

    def generate(self, prompt, n, sp, on_token=None):
        reply = [ord(c) for c in "Ciao! è un test. FINE altro"]
        out = []
        for t in reply[:n]:
            out.append(t)
            if on_token and on_token(t) is False:
                break
        return out, {"prompt_tokens": len(prompt), "completion_tokens": len(out), "prefill_tok_s": 1,
                     "decode_tok_s": 1, "prefilled_tokens": len(prompt), "finish_reason": "length"}

    def close(self):
        pass


def test_server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(FakeEngine(), threading.Lock()))
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}/v1/chat/completions"

    def post(body):
        req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        return urllib.request.urlopen(req).read().decode()

    r = json.loads(post({"messages": [{"role": "user", "content": "hi"}], "stop": [" FINE"]}))
    assert r["choices"][0]["message"]["content"] == "Ciao! è un test.", r
    sse = post({"messages": [{"role": "user", "content": "hi"}], "stream": True, "stop": " FINE"})
    parts = [json.loads(l[6:]) for l in sse.splitlines() if l.startswith("data: {")]
    text = "".join(p["choices"][0]["delta"].get("content", "") for p in parts)
    assert text == "Ciao! è un test." and sse.strip().endswith("[DONE]"), text
    assert parts[-1]["choices"][0]["finish_reason"] == "stop"
    models = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models").read())
    assert models["data"][0]["id"] == "inkling-2-mini"
    srv.shutdown()
    print("streaming:", repr(text))


if __name__ == "__main__":
    test_server()
    print("OK")
