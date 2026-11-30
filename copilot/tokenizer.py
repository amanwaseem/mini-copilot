"""Turn Python source into token sequences for the n-gram models.

Two granularities:
  * word level: names, keywords, operators, literals (via the stdlib tokenize module)
  * letter level: individual characters
"""

import io
import keyword
import re
import tokenize

# Special tokens
BOS = "<s>"        # start of file
EOS = "</s>"       # end of file
NEWLINE = "<NL>"
INDENT = "<INDENT>"
DEDENT = "<DEDENT>"
STR = "<STR>"      # string literals are collapsed so the vocabulary stays small
NUM = "<NUM>"

# detokenize / join_completion spacing rules
NO_SPACE_BEFORE = {")", "]", "}", ",", ":", ".", "(", "["}
NO_SPACE_AFTER = {"(", "[", "{", "."}
_CLOSING = {")", "]", "}", ",", ":"}
_ATTACHING = {"(", "[", "."}            # call, subscript, attribute
_CLOSED_ATOM = {")", "]", "}", '"', "'"}  # f(x)(, a[1][, "s".
_INT_AT_END = re.compile(r"(?<![\w.])\d[\d_]*$")  # an integer literal right before the cursor

_SKIP = {tokenize.COMMENT, tokenize.ENCODING, tokenize.ENDMARKER, tokenize.NL}


def word_tokens(source: str, collapse_literals: bool = True) -> list[str]:
    """Split source code into word-level tokens.

    Tolerates incomplete code (the end of a half-typed line): tokenizing stops
    at the first error and returns what was read so far.
    """
    out: list[str] = []
    readline = io.StringIO(source).readline
    try:
        for tok in tokenize.generate_tokens(readline):
            if tok.type in _SKIP:
                continue
            if tok.type == tokenize.NEWLINE:
                out.append(NEWLINE)
            elif tok.type == tokenize.INDENT:
                out.append(INDENT)
            elif tok.type == tokenize.DEDENT:
                out.append(DEDENT)
            elif collapse_literals and tok.type == tokenize.STRING:
                out.append(STR)
            elif collapse_literals and tok.type == tokenize.NUMBER:
                out.append(NUM)
            elif tok.string:
                out.append(tok.string)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    # tokenize closes an unfinished last line with an implicit NEWLINE and
    # DEDENTs; drop them so the context ends where the cursor actually is
    if not source.endswith("\n"):
        while out and out[-1] in (NEWLINE, DEDENT):
            out.pop()
    return out


def letter_tokens(source: str) -> list[str]:
    """Split source code into single characters."""
    return list(source)


def is_keyword(token: str) -> bool:
    return keyword.iskeyword(token)


def join_completion(prefix: str, completion: str, word_level: bool) -> str:
    """The text inserted at the cursor for `completion`.

    Token-level completions start a new token, so they get a leading space when
    the cursor is right after a non-space character, except where Python code
    is normally written without one:
      * after `.`, `(`, `[`, `{`               json. + dumps    -> json.dumps
      * before `)`, `]`, `}`, `,`, `:`          foo(x + )        -> foo(x)
      * `(`, `[`, `.` right after a name, a closing bracket or a string
                                                print + (        -> print(
    A space is kept after keywords and operators (`return (a)`, `x = [1]`) and
    between an integer and `.` (`1.real` is a syntax error, `1 .real` is not).
    Letter-level completions continue the current word and are inserted as
    they are.
    """
    if not (word_level and completion and prefix) or prefix[-1].isspace():
        return completion
    last, first = prefix[-1], completion[0]
    if last in NO_SPACE_AFTER or first in _CLOSING:
        return completion
    if first in _ATTACHING:
        if last in _CLOSED_ATOM:
            return completion
        name = re.search(r"\w+$", prefix)
        if name and not keyword.iskeyword(name.group()) and not (
                first == "." and _INT_AT_END.search(prefix)):
            return completion
    return " " + completion


def detokenize(tokens: list[str]) -> str:
    """Rough inverse of word_tokens, used to show suggestions to the user."""
    pieces: list[str] = []
    prev = None
    for tok in tokens:
        if tok == NEWLINE:
            pieces.append("\n")
        elif tok in (INDENT, DEDENT, BOS, EOS):
            continue
        else:
            text = {STR: '""', NUM: "0"}.get(tok, tok)
            if pieces and prev not in NO_SPACE_AFTER and tok not in NO_SPACE_BEFORE and pieces[-1] != "\n":
                pieces.append(" ")
            pieces.append(text)
        prev = tok
    return "".join(pieces)
