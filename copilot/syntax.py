"""Syntax compliance check for predictions made on truncated code.

The evaluation cuts every test file at a cursor position, so the code before
the cursor is almost never valid Python on its own (an open bracket, a block
header with no body, half an expression). Python's `ast` parser rejects such
code outright, so a prediction can't be checked by parsing it directly.

Instead, the missing syntax is filled in first:

  1. track which brackets are still open (with the error-tolerant `tokenize`
     module, which reads incomplete code without failing),
  2. append small endings: a placeholder expression `_`, the matching closing
     brackets, a `:` and an indented `pass` body for an unfinished block header,
  3. parse each filled-in version with `ast`.

If any filled-in version parses, the code can still be finished as valid
Python. A prediction is *syntax compliant* if the context was finishable
before the prediction and is still finishable after it.

Only the code from the start of the current top-level statement is parsed,
which keeps the check fast on long files.
"""

import ast
import io
import re
import tokenize
import warnings

_PAIRS = {"(": ")", "[": "]", "{": "}"}
# clause keywords that can't start a statement on their own
_CLAUSES = re.compile(r"(else|elif|except|finally|case)\b")

# endings tried before the closing brackets (finish the expression inside them)
_INNER = ["", " _", " _:", ": _", " in _", " _ in _"]
# endings tried after the closing brackets (finish the statement)
_OUTER = ["", " _", ":", " _:", " in _:", " = _", " _: _", " import _",
          "():", "(_):", " else _", " _ else _"]


def _statement_start(source: str) -> str:
    """The code from the start of the last top-level statement onward."""
    lines = source.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    for i in range(len(lines) - 1, -1, -1):
        line = lines[i]
        if line[:1] and not line[:1].isspace() and line[:1] not in "#)]}" \
                and not _CLAUSES.match(line) and not line.startswith("@") \
                and not _inside_triple_quotes(source[:offsets[i]]):
            # include decorators directly above a def / class
            while i > 0 and lines[i - 1].startswith("@"):
                i -= 1
            return "".join(lines[i:])
    return source


def _inside_triple_quotes(before: str) -> bool:
    """Rough check: does `before` end inside a triple-quoted string (e.g. a docstring)?"""
    return before.count('"""') % 2 == 1 or before.count("'''") % 2 == 1


def open_brackets(source: str) -> str | None:
    """Closing brackets needed to balance `source`, innermost first.

    Returns None if the brackets are already wrongly nested, or the code ends
    inside a string, since no ending can fix that.
    """
    stack: list[str] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.ERRORTOKEN and tok.string.strip() in ("'", '"'):
                return None
            if tok.type != tokenize.OP:
                continue
            if tok.string in _PAIRS:
                stack.append(_PAIRS[tok.string])
            elif tok.string in _PAIRS.values():
                if not stack or stack.pop() != tok.string:
                    return None
    except tokenize.TokenError as exc:
        if "string" in str(exc).lower():
            return None  # unterminated (triple-quoted) string
    except (IndentationError, SyntaxError):
        pass
    return "".join(reversed(stack))


def _parses(source: str) -> bool:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            ast.parse(source)
            return True
        except (SyntaxError, ValueError, MemoryError, RecursionError):
            return False


def _with_body(source: str) -> str:
    """Add an indented `pass` after a block header that has no body yet."""
    if not source.rstrip().endswith(":"):
        return source
    last = source.rstrip().splitlines()[-1]
    indent = last[: len(last) - len(last.lstrip())]
    return source.rstrip() + "\n" + indent + "    pass\n"


def fill_missing(source: str) -> list[str]:
    """Versions of `source` with the missing syntax tokens filled in."""
    code = _statement_start(source)
    closers = open_brackets(code)
    if closers is None:
        return []
    inner = _INNER if closers else [""]
    out = []
    for a in inner:
        for b in _OUTER:
            out.append(_with_body(code + a + closers + b))
    return out


def can_complete(source: str) -> bool:
    """True if some filled-in version of `source` is valid Python."""
    if not source.strip():
        return True
    return any(_parses(candidate) for candidate in fill_missing(source))


def is_valid(prefix: str, completion: str) -> bool:
    """True if `prefix + completion` can still be finished as valid Python.

    If the prefix itself can't be finished (an earlier error, a cut inside a
    string, or syntax the parser doesn't support) the prediction can't be
    judged, so it is accepted.
    """
    if not can_complete(prefix):
        return True
    return can_complete(prefix + completion)


def checkable(prefix: str) -> bool:
    """True if predictions after `prefix` can be judged for syntax compliance."""
    return can_complete(prefix)
