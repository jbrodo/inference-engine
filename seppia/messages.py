"""Separazione del ragionamento dalla risposta nell'output del modello.

Inkling 2 emette messaggi del tipo
    <|message_model|><|content_thinking|>ragionamento<|end_message|><|message_model|><|content_text|>risposta<|end_message|>
Il chat template li rappresenta con i campi `reasoning_content` e `content` del messaggio dell'assistente.
"""

from __future__ import annotations

THINKING = "<|content_thinking|>"
TEXT = "<|content_text|>"
END = "<|end_message|>"
START = "<|message_model|>"


class OutputParser:
    """Smista i token generati fra ragionamento e risposta.

    Con un tokenizer che non conosce i marcatori, o con `separate=False` (testo libero), ogni token è risposta.
    """

    def __init__(self, tokenizer, separate: bool = True):
        self.tok = tokenizer
        self.ids: dict[str, int] = {}
        convert = getattr(tokenizer, "convert_tokens_to_ids", None) if separate else None
        if convert is not None:
            unk = getattr(tokenizer, "unk_token_id", None)
            for key, name in (("thinking", THINKING), ("text", TEXT), ("end", END), ("start", START)):
                i = convert(name)
                if isinstance(i, int) and i >= 0 and i != unk:
                    self.ids[key] = i
        self.enabled = {"thinking", "text", "end"} <= self.ids.keys()
        self.kind: str | None = None
        self.parts: dict[str, list[int]] = {"reasoning": [], "content": []}

    def feed(self, token: int) -> None:
        if not self.enabled:
            self.parts["content"].append(token)
        elif token == self.ids["thinking"]:
            self.kind = "reasoning"
        elif token == self.ids["text"]:
            self.kind = "content"
        elif token == self.ids["end"] or token == self.ids.get("start"):
            self.kind = None
        elif self.kind is not None:
            self.parts[self.kind].append(token)

    def texts(self) -> tuple[str, str]:
        """(ragionamento, risposta) del testo generato finora."""
        decode = lambda ids: self.tok.decode(ids, skip_special_tokens=True) if ids else ""  # noqa: E731
        return decode(self.parts["reasoning"]), decode(self.parts["content"])


def split_output(tokenizer, ids: list[int]) -> tuple[str, str]:
    parser = OutputParser(tokenizer)
    for t in ids:
        parser.feed(t)
    return parser.texts()
