import importlib.util

import pytest

from copilot.evaluate import edit_distance
from copilot.models import LetterModel, NgramModel, WordModel
from copilot.tokenizer import NEWLINE, STR, word_tokens

CORPUS = [
    "import os\nimport sys\n\ndef main():\n    print('hello')\n\nif __name__ == '__main__':\n    main()\n",
    "import os\nimport json\n\ndef load(path):\n    with open(path) as f:\n        return json.load(f)\n",
    "import os\n\ndef main():\n    print('world')\n",
]


def test_word_tokens_basic():
    toks = word_tokens("x = foo('a', 1)\n")
    assert toks[:3] == ["x", "=", "foo"]
    assert STR in toks and NEWLINE in toks


def test_word_tokens_incomplete_code():
    # an unfinished line must not raise
    assert word_tokens("def f(a, b")[:3] == ["def", "f", "("]


def test_ngram_counts_and_laplace():
    m = NgramModel(2).fit([["a", "b", "a", "b", "a", "c"]])
    assert m.predict_next(["a"]) == "b"
    assert m.prob(["a"], "b") > m.prob(["a"], "c") > m.prob(["a"], "zzz") > 0


def test_ngram_backoff_to_shorter_context():
    m = NgramModel(3).fit([["x", "y", "z"]])
    assert m.predict_next(["unseen", "y"]) == "z"


def test_word_model_completes_import():
    model = WordModel(n=3).fit(CORPUS)
    assert model.complete_tokens("import os\nimport ")[0] in {"sys", "json", "os"}
    assert model.complete_tokens("def main ( ")[:2] == [")", ":"]


def test_letter_model_completes_word():
    model = LetterModel(n=4).fit(CORPUS)
    assert model.complete("imp") == "ort"


def test_edit_distance():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("", "abc") == 3


@pytest.mark.skipif(importlib.util.find_spec("parso") is None, reason="parso not installed")
def test_ast_model_runs():
    from copilot.models import AstModel
    from copilot.models.ast_model import is_valid, scope_at_end

    model = AstModel(n=3).fit(CORPUS)
    assert model.complete_tokens("import os\nimport ")[0] in {"sys", "json", "os"}
    assert scope_at_end("def f(x):\n    ") == "funcdef"
    assert scope_at_end("class A:\n    ") == "classdef"
    assert is_valid("x = foo(", "1)")
    assert is_valid("def f(x):\n    if x", " <")
    assert is_valid("def f() -> None", ":")
    assert not is_valid("x = ", ")")
    assert not is_valid("def f() -> None", " ]")
