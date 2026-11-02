"""Letter (character) n-gram model: completes the word currently being typed."""

from ..tokenizer import letter_tokens
from .ngram import NgramModel

# characters that end an identifier, so a completion stops there
WORD_BREAKS = set(" \t\n()[]{}:,.=+-*/%<>!'\"#")


class LetterModel:
    name = "letter"

    def __init__(self, n: int = 5):
        self.n = n
        self.model = NgramModel(n, pad="\x02")

    def fit(self, sources: list[str]) -> "LetterModel":
        self.model.fit(letter_tokens(src) for src in sources)
        return self

    def complete(self, prefix: str, max_len: int = 20) -> str:
        """Characters predicted to follow `prefix`, up to the end of the word."""
        return "".join(self.model.generate(list(prefix), max_len=max_len, stop=WORD_BREAKS))

    def predict_next(self, prefix: str) -> str | None:
        return self.model.predict_next(list(prefix))
