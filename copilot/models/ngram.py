"""Generic n-gram language model with Laplace smoothing and backoff.

Counts are kept in collections.Counter objects keyed by context tuples, so the
same class works for letters, word tokens, or any other symbol sequence.
"""

from collections import Counter, defaultdict
from typing import Hashable, Iterable, Sequence


class NgramModel:
    def __init__(self, n: int, pad: str = "<s>"):
        if n < 1:
            raise ValueError("n must be >= 1")
        self.n = n
        self.pad = pad
        # counts[k][context] -> Counter of next symbols, for context length k = 0..n-1
        self.counts: list[defaultdict[tuple, Counter]] = [defaultdict(Counter) for _ in range(n)]
        self.vocab: set[Hashable] = set()

    # ---------- training ----------
    def fit(self, sequences: Iterable[Sequence[Hashable]]) -> "NgramModel":
        for seq in sequences:
            padded = [self.pad] * (self.n - 1) + list(seq)
            for i in range(self.n - 1, len(padded)):
                self.update(padded[i - self.n + 1:i], padded[i])
        return self

    def update(self, history: Sequence[Hashable], symbol: Hashable) -> None:
        """Count `symbol` after every suffix (length 0..n-1) of `history`."""
        self.vocab.add(symbol)
        ctx = self._context(history)
        for k in range(self.n):
            self.counts[k][ctx[len(ctx) - k:] if k else ()][symbol] += 1

    # ---------- scoring ----------
    def prob(self, context: Sequence[Hashable], symbol: Hashable) -> float:
        """Laplace-smoothed P(symbol | last n-1 symbols of context)."""
        ctx = self._context(context)
        counter = self.counts[len(ctx)].get(ctx, Counter())
        V = len(self.vocab) + 1  # +1 for unknown
        return (counter[symbol] + 1) / (sum(counter.values()) + V)

    # ---------- prediction ----------
    def next_candidates(self, context: Sequence[Hashable], k: int = 5,
                        min_context: int = 0) -> list[tuple[Hashable, int]]:
        """Top-k next symbols, backing off to shorter contexts (down to
        `min_context` symbols) when the full context was never seen."""
        ctx = self._context(context)
        for length in range(len(ctx), min_context - 1, -1):
            sub = ctx[len(ctx) - length:] if length else ()
            counter = self.counts[length].get(sub)
            if counter:
                return counter.most_common(k)
        return []

    def predict_next(self, context: Sequence[Hashable]):
        cands = self.next_candidates(context, k=1)
        return cands[0][0] if cands else None

    def generate(self, context: Sequence[Hashable], max_len: int = 10, stop: set | None = None) -> list:
        """Greedy continuation until a stop symbol or max_len."""
        context = list(context)
        out = []
        for _ in range(max_len):
            nxt = self.predict_next(context)
            if nxt is None or (stop and nxt in stop):
                break
            out.append(nxt)
            context.append(nxt)
        return out

    def _context(self, context: Sequence[Hashable]) -> tuple:
        if self.n == 1:
            return ()
        padded = [self.pad] * (self.n - 1) + list(context)
        return tuple(padded[-(self.n - 1):])
