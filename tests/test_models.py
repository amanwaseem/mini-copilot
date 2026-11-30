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


def test_syntax_fill_missing():
    from copilot.syntax import can_complete, is_valid, open_brackets

    assert open_brackets("x = foo(a[1") == "])"
    assert open_brackets("x = foo(]") is None
    # truncated code that can still be finished
    for prefix in ["def f(x", "for i in", "x = [i for i", "from os", "class A", "def f(x):\n    if x ==",
                   "with open(p) as", "y = {'a':", "@property\ndef f(self"]:
        assert can_complete(prefix), prefix
    assert is_valid("x = foo(", "1)")
    assert is_valid("def f(x):\n    if x", " <")
    assert is_valid("def f() -> None", ":")
    assert not is_valid("x = ", ")")
    assert not is_valid("def f() -> None", " ]")
    assert not is_valid("import os\nfor i in range(3", ") = =")


def test_split_is_about_70_30():
    from copilot.data.dataset import split_projects

    sizes = {f"p{i}": s for i, s in enumerate([500, 1200, 3000, 800, 2500, 700, 4000, 900, 1500, 600, 2000, 1000])}
    test = split_projects(sizes, 0.3, seed=329)
    share = sum(sizes[p] for p in test) / sum(sizes.values())
    assert 0.25 <= share <= 0.35
    assert 0 < len(test) < len(sizes)


def test_models_accept_n_1_to_10():
    for n in (1, 10):
        assert LetterModel(n=n).fit(CORPUS).complete("imp") is not None
        assert WordModel(n=n).fit(CORPUS).complete_tokens("import ") is not None


@pytest.mark.skipif(importlib.util.find_spec("parso") is None, reason="parso not installed")
def test_ast_completions_never_break_a_completable_prefix():
    from copilot.evaluate import sample_positions
    from copilot.models import AstModel
    from copilot.syntax import checkable, is_valid
    from copilot.tokenizer import detokenize, join_completion

    source = "\n".join(CORPUS)
    for n in (2, 4):
        model = AstModel(n=n).fit(CORPUS)
        for prefix, _ in sample_positions([source], 40, seed=n, unit="token"):
            text = join_completion(prefix, detokenize(model.complete_tokens(prefix)), word_level=True)
            assert not checkable(prefix) or is_valid(prefix, text), (prefix, text)


@pytest.mark.skipif(importlib.util.find_spec("parso") is None, reason="parso not installed")
def test_ast_checks_the_displayed_text_not_the_raw_token():
    from copilot.models import AstModel

    # after `print(x` the training data says a string comes next: `x <STR>` would
    # parse as a comparison, but the inserted text `x ""` is a syntax error
    model = AstModel(n=3).fit(["print(x 'a')\n"] * 5 + ["print(x)\n"])
    assert model.complete_tokens("print(x")[:1] == [")"]


@pytest.mark.skipif(importlib.util.find_spec("parso") is None, reason="parso not installed")
def test_ast_stops_when_every_candidate_is_invalid():
    from copilot.models import AstModel

    # the only continuation ever seen after `= x` is `)`, which is invalid here
    model = AstModel(n=2).fit(["f(y = x)\n"])
    assert model.complete_tokens("y = x") == []
    assert model.complete_tokens("y = x", check_valid=False)[:1] == [")"]
