"""Turn Python source into token sequences for the n-gram models.

Two granularities:
  * word level: names, keywords, operators, literals (via the stdlib tokenize module)
  * letter level: individual characters
"""

import io
import keyword
import tokenize

# Special tokens
BOS = "<s>"        # start of file
EOS = "</s>"       # end of file
NEWLINE = "<NL>"
INDENT = "<INDENT>"
DEDENT = "<DEDENT>"
STR = "<STR>"      # string literals are collapsed so the vocabulary stays small
NUM = "<NUM>"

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


def detokenize(tokens: list[str]) -> str:
    """Rough inverse of word_tokens, used to show suggestions to the user."""
    pieces: list[str] = []
    no_space_before = {")", "]", "}", ",", ":", ".", "(", "["}
    no_space_after = {"(", "[", "{", "."}
    prev = None
    for tok in tokens:
        if tok == NEWLINE:
            pieces.append("\n")
        elif tok in (INDENT, DEDENT, BOS, EOS):
            continue
        else:
            text = {STR: '""', NUM: "0"}.get(tok, tok)
            if pieces and prev not in no_space_after and tok not in no_space_before and pieces[-1] != "\n":
                pieces.append(" ")
            pieces.append(text)
        prev = tok
    return "".join(pieces)
