"""Syntax-aware n-gram model.

Each prediction is conditioned on the syntactic scope around the cursor
(module level, class body, function body, inside an if / for / with / try,
an import, an argument list, ...) as well as the last n-1 tokens. A separate
n-gram table is kept per scope, with a scope-free model as the fallback.

parso is used because the built-in `ast` module fails on incomplete code,
while parso returns a tree with error nodes instead. Error nodes are skipped
when looking for the scope, so half-typed code gets the same scope label as
the finished code seen in training.

Completions are filtered with `is_valid`, which uses the standard library
compiler (codeop, the incremental front end to the same parser `ast` uses)
to reject suggestions after which the code can no longer be finished.
"""

import codeop
import warnings
from collections import defaultdict

from ..tokenizer import BOS, NEWLINE, detokenize
from .ngram import NgramModel

SCOPES = {
    "file_input", "classdef", "funcdef", "lambdef",
    "if_stmt", "for_stmt", "while_stmt", "with_stmt", "try_stmt",
    "import_name", "import_from", "decorator", "return_stmt",
    "arglist", "parameters", "atom", "subscript",
}


def _parso():
    import parso  # imported lazily so the other models work without it
    return parso


def scope_of(node) -> str:
    """Nearest enclosing scope type, skipping parso error nodes."""
    while node is not None:
        if node.type in SCOPES:
            return node.type
        node = node.parent
    return "file_input"


def leaves(source: str) -> list[tuple[str, str]]:
    """(scope, token) for every leaf in the file, in order."""
    tree = _parso().parse(source)
    out = []
    leaf = tree.get_first_leaf()
    while leaf is not None:
        if leaf.type == "newline":
            out.append(("newline", NEWLINE))
        elif leaf.type != "endmarker" and leaf.value.strip():
            value = {"string": "<STR>", "number": "<NUM>"}.get(leaf.type, leaf.value)
            out.append((scope_of(leaf.parent), value))
        leaf = leaf.get_next_leaf()
    return out


def scope_at_end(source: str) -> str:
    """Scope the next token typed at the end of `source` would belong to."""
    pairs = leaves(source)
    at_line_start = not source.splitlines()[-1].strip() if source.strip() else True
    if not pairs or source.endswith("\n") or at_line_start:
        # at the start of a new line: use the scope of the enclosing block
        tree = _parso().parse(source + "pass\n")
        return scope_of(tree.get_last_leaf().get_previous_leaf().parent.parent)
    return pairs[-1][0]


# Small endings tried to see whether half-typed code can still be finished.
# `_` stands in for any expression.
_CLOSERS = ["", " _", ":", " _:", ")", " _)", "]", " _]", "}", " _}",
            " in _:", " = _", " _: _", "):", " _):", "\n    pass"]


def _compiles(source: str) -> bool:
    """Valid Python, or valid so far with an open bracket / block (codeop)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            codeop.compile_command(source, symbol="exec")
            return True
        except (SyntaxError, ValueError, OverflowError):
            return False


def can_complete(source: str) -> bool:
    """True if some short ending turns `source` into valid Python."""
    return any(_compiles(source + end) for end in _CLOSERS)


def is_valid(prefix: str, completion: str) -> bool:
    """True if `prefix + completion` can still be finished as valid Python.

    If the prefix itself can't be completed (e.g. an earlier line has an
    error, or it uses syntax from another Python version) we can't judge,
    so every completion is accepted.
    """
    if not can_complete(prefix):
        return True
    return can_complete(prefix + completion)


class AstModel:
    name = "ast"

    def __init__(self, n: int = 4):
        self.n = n
        self.by_scope: defaultdict[str, NgramModel] = defaultdict(lambda: NgramModel(n, pad=BOS))
        self.fallback = NgramModel(n, pad=BOS)

    def fit(self, sources: list[str]) -> "AstModel":
        for src in sources:
            pairs = leaves(src)
            tokens = [tok for _, tok in pairs]
            self.fallback.fit([tokens])
            for i, (scope, tok) in enumerate(pairs):
                self.by_scope[scope].update(tokens[max(0, i - self.n + 1):i], tok)
        return self

    def _candidates(self, scope: str, history: list[str]) -> list[str]:
        # scope-specific table first, requiring at least one token of context
        if scope in self.by_scope:
            cands = self.by_scope[scope].next_candidates(history, k=5, min_context=1)
            if cands:
                return [tok for tok, _ in cands]
        return [tok for tok, _ in self.fallback.next_candidates(history, k=5)]

    def complete_tokens(self, prefix: str, max_tokens: int = 6, check_valid: bool = True) -> list[str]:
        history = [tok for _, tok in leaves(prefix)]
        scope = scope_at_end(prefix)
        out: list[str] = []
        for _ in range(max_tokens):
            cands = self._candidates(scope, history)
            if not cands:
                break
            choice = cands[0]
            if check_valid:
                for tok in cands:
                    if tok == NEWLINE or is_valid(prefix + " " + detokenize(out), " " + tok):
                        choice = tok
                        break
            if choice == NEWLINE:
                break
            out.append(choice)
            history.append(choice)
            scope = scope_at_end(prefix + " " + detokenize(out))
        return out

    def complete(self, prefix: str, max_tokens: int = 6) -> str:
        return detokenize(self.complete_tokens(prefix, max_tokens))
