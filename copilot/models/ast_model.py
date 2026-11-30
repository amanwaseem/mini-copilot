"""Syntax-aware n-gram model.

Each prediction is conditioned on the syntactic scope around the cursor
(module level, class body, function body, inside an if / for / with / try,
an import, an argument list, ...) as well as the last n-1 tokens. A separate
n-gram table is kept per scope, with a scope-free model as the fallback.

parso is used because the built-in `ast` module fails on incomplete code,
while parso returns a tree with error nodes instead. Error nodes are skipped
when looking for the scope, so half-typed code gets the same scope label as
the finished code seen in training.

Completions are filtered with `is_valid` (see copilot/syntax.py): the
missing syntax tokens after the cursor are filled in and the result is parsed
with `ast`, so suggestions that would make the code impossible to finish as
valid Python are skipped in favour of the next-best candidate. If no
candidate keeps the code valid, the completion stops there.
"""

from collections import defaultdict

from ..tokenizer import BOS, NEWLINE, detokenize, join_completion
from ..syntax import can_complete, is_valid  # noqa: F401  (re-exported)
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


_LEAF_CACHE: dict[str, list[tuple[str, str]]] = {}


def training_leaves(source: str) -> list[tuple[str, str]]:
    """`leaves` for a training file, cached so models for several n share one parse."""
    if source not in _LEAF_CACHE:
        _LEAF_CACHE[source] = leaves(source)
    return _LEAF_CACHE[source]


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


class AstModel:
    name = "ast"

    def __init__(self, n: int = 4):
        self.n = n
        self.by_scope: defaultdict[str, NgramModel] = defaultdict(lambda: NgramModel(n, pad=BOS))
        self.fallback = NgramModel(n, pad=BOS)

    def fit(self, sources: list[str]) -> "AstModel":
        for src in sources:
            pairs = training_leaves(src)
            tokens = [tok for _, tok in pairs]
            self.fallback.fit([tokens])
            for i, (scope, tok) in enumerate(pairs):
                self.by_scope[scope].update(tokens[max(0, i - self.n + 1):i], tok)
        return self

    def _candidates(self, scope: str, history: list[str]) -> list[str]:
        # scope-specific table first, requiring at least one token of context
        if scope in self.by_scope:
            cands = self.by_scope[scope].next_candidates(history, k=5, min_context=min(1, self.n - 1))
            if cands:
                return [tok for tok, _ in cands]
        return [tok for tok, _ in self.fallback.next_candidates(history, k=5)]

    def complete_tokens(self, prefix: str, max_tokens: int = 6, check_valid: bool = True) -> list[str]:
        history = [tok for _, tok in leaves(prefix)]
        scope = scope_at_end(prefix)
        # if the prefix is already broken, no candidate can be judged: don't filter
        check_valid = check_valid and can_complete(prefix)
        out: list[str] = []
        for _ in range(max_tokens):
            cands = self._candidates(scope, history)
            if not cands:
                break
            if check_valid:
                # check the text that will actually be inserted (<STR> shows as "")
                choice = next((tok for tok in cands if tok == NEWLINE or can_complete(
                    prefix + join_completion(prefix, detokenize(out + [tok]), word_level=True))), None)
                if choice is None:  # every candidate would break the syntax: stop here
                    break
            else:
                choice = cands[0]
            if choice == NEWLINE:
                break
            out.append(choice)
            history.append(choice)
            # the scope of the text that is actually inserted (no space after `.`)
            scope = scope_at_end(prefix + join_completion(prefix, detokenize(out), word_level=True))
        return out

    def complete(self, prefix: str, max_tokens: int = 6) -> str:
        return detokenize(self.complete_tokens(prefix, max_tokens))
