import math

import pytest

from copilot.evaluate import evaluate_model, sample_positions
from copilot.models import LetterModel, WordModel
from copilot.syntax import can_complete, checkable, fill_missing, is_valid
from copilot.tokenizer import join_completion


@pytest.mark.parametrize("source", [
    "x = foo(",                     # open bracket
    "x = foo(bar[1",                # nested open brackets
    "def f(x)",                     # missing colon
    "def f(x):\n    if x",          # missing colon and block body
    "for i in",                     # missing iterable
    "x =",                          # missing expression
    "import os\n",                  # already complete
])
def test_can_complete_fills_missing_tokens(source):
    assert can_complete(source)
    assert fill_missing(source)


@pytest.mark.parametrize("source", ["x = )", "def f() -> None ]", "if if"])
def test_can_complete_rejects_broken_code(source):
    assert not can_complete(source)


def test_cannot_judge_a_cut_inside_a_string():
    assert not checkable('def f():\n    """abc')
    assert fill_missing('x = "abc') == []


def test_join_completion():
    assert join_completion("import", "os", word_level=True) == " os"
    assert join_completion("import ", "os", word_level=True) == "os"
    assert join_completion("", "import", word_level=True) == "import"
    assert join_completion("imp", "ort", word_level=False) == "ort"
    assert join_completion("x", "", word_level=True) == ""
    # same spacing rules as detokenize
    assert join_completion("json.", "dumps", word_level=True) == "dumps"
    assert join_completion("foo(", "x", word_level=True) == "x"
    assert join_completion("foo(x", ")", word_level=True) == ")"
    assert join_completion("print", "(", word_level=True) == "("
    assert join_completion("f(x)", "(", word_level=True) == "("
    assert join_completion('"a"', ".join", word_level=True) == ".join"
    assert join_completion("items", "[0]", word_level=True) == "[0]"
    # keep the space after operators, keywords and integers
    assert join_completion("x =", "[1]", word_level=True) == " [1]"
    assert join_completion("return", "(a)", word_level=True) == " (a)"
    assert join_completion("x = 1", ".real", word_level=True) == " .real"
    assert join_completion("x = 1.5", ".real", word_level=True) == ".real"
    assert join_completion("x1", ".real", word_level=True) == ".real"


@pytest.mark.parametrize("prefix,completion", [
    ("x =", "[1]"), ("def f(a):\n    return", "(a)"), ("x = 1", ".real"), ("print", "(x)"),
    ("json.", "dumps"), ("foo(x", ")"), ("if x", ":"), ("y = 0x1F", ".bit_length()"),
])
def test_join_completion_keeps_valid_code_valid(prefix, completion):
    assert is_valid(prefix, join_completion(prefix, completion, word_level=True))


@pytest.mark.parametrize("model_cls", [LetterModel, WordModel])
def test_evaluate_model_reports_syntax_validity(model_cls, corpus):
    model = model_cls(n=3).fit(corpus)
    unit = "char" if model.name == "letter" else "token"
    # sample_positions skips files under 200 characters, so join the corpus into one file
    pairs = sample_positions(["\n".join(corpus)], 30, seed=1, unit=unit)
    assert len(pairs) == 30
    res = evaluate_model(model, pairs)
    assert set(res) == {"accuracy", "edit_distance", "syntax_valid", "samples", "syntax_checked"}
    assert 0.0 <= res["syntax_valid"] <= 1.0
    assert 0 < res["syntax_checked"] <= res["samples"]


class _ConstantModel:
    """Always suggests the same tokens, to test the metric itself."""
    name = "word"

    def __init__(self, tokens):
        self.tokens = tokens

    def complete_tokens(self, prefix, max_tokens=6):
        return list(self.tokens)


def test_syntax_valid_counts_invalid_and_skips_empty_predictions():
    pairs = [("x = foo(", "1)"), ("y = ", "2")]
    res = evaluate_model(_ConstantModel([")"]), pairs)
    assert res["syntax_valid"] == 0.5 and res["syntax_checked"] == 2
    empty = evaluate_model(_ConstantModel([]), pairs)
    assert empty["syntax_checked"] == 0 and math.isnan(empty["syntax_valid"])
