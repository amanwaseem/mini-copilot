"""Word (token) n-gram model: predicts the next tokens after the cursor."""

from ..tokenizer import BOS, NEWLINE, detokenize, word_tokens
from .ngram import NgramModel


class WordModel:
    name = "word"

    def __init__(self, n: int = 4):
        self.n = n
        self.model = NgramModel(n, pad=BOS)

    def fit(self, sources: list[str]) -> "WordModel":
        self.model.fit(word_tokens(src) for src in sources)
        return self

    def predict_next_token(self, context_tokens: list[str]) -> str | None:
        return self.model.predict_next(context_tokens)

    def complete_tokens(self, prefix: str, max_tokens: int = 6) -> list[str]:
        """Tokens predicted to follow `prefix`, stopping at the end of the line."""
        return self.model.generate(word_tokens(prefix), max_len=max_tokens, stop={NEWLINE})

    def complete(self, prefix: str, max_tokens: int = 6) -> str:
        return detokenize(self.complete_tokens(prefix, max_tokens))
