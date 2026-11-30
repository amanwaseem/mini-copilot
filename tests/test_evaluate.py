import importlib.util

import pytest

from copilot.evaluate import best_settings, parse_args, save
from copilot.models import LetterModel, WordModel


def _row(model, n, acc, edit):
    return {"model": model, "n": n, "accuracy": acc, "edit_distance": edit,
            "syntax_valid": 0.9, "samples": 10, "syntax_checked": 8}


def test_default_ns_cover_1_to_10():
    assert parse_args([]).n == list(range(1, 11))


def test_best_settings_picks_highest_accuracy_per_model():
    rows = [_row("word", 2, 0.20, 12.0), _row("word", 4, 0.30, 11.0), _row("word", 6, 0.25, 10.0),
            _row("letter", 3, 0.40, 5.0), _row("letter", 6, 0.58, 4.0)]
    best = {r["model"]: r["n"] for r in best_settings(rows)}
    assert best == {"word": 4, "letter": 6}


def test_best_settings_breaks_ties_with_edit_distance():
    rows = [_row("ast", 4, 0.21, 14.7), _row("ast", 5, 0.21, 14.1), _row("ast", 6, 0.21, 15.0)]
    assert best_settings(rows)[0]["n"] == 5


def test_best_settings_empty():
    assert best_settings([]) == []


@pytest.mark.skipif(importlib.util.find_spec("matplotlib") is None, reason="matplotlib not installed")
def test_save_writes_csvs_and_three_charts(tmp_path):
    rows = [_row(m, n, 0.1 * n, 10 - n) for m in ("letter", "word") for n in (1, 2, 3)]
    save(rows, tmp_path)
    for name in ("results.csv", "best_settings.csv", "accuracy.png",
                 "edit_distance.png", "syntax_valid.png"):
        assert (tmp_path / name).exists(), name
    assert "syntax_valid" in (tmp_path / "results.csv").read_text().splitlines()[0]


@pytest.mark.parametrize("model_cls", [LetterModel, WordModel])
def test_models_work_at_n_1(model_cls, corpus):
    model = model_cls(n=1).fit(corpus)
    assert isinstance(model.complete("import os\nimport "), str)


@pytest.mark.skipif(importlib.util.find_spec("parso") is None, reason="parso not installed")
def test_ast_model_at_n_1_is_a_unigram_per_scope(corpus):
    from copilot.models import AstModel

    model = AstModel(n=1).fit(corpus)
    # with no context, each scope's own unigram counts answer
    per_scope = [tok for tok, _ in model.by_scope["import_name"].next_candidates([], k=5)]
    assert model._candidates("import_name", ["import"]) == per_scope
    assert isinstance(model.complete_tokens("import os\nimport "), list)


def test_parse_args_writes_to_results_by_default_and_out_overrides(tmp_path):
    from copilot.evaluate import RESULTS_DIR, parse_args

    assert parse_args([]).out == RESULTS_DIR
    assert parse_args(["--out", str(tmp_path)]).out == tmp_path


@pytest.mark.parametrize("argv", [["--n", "0"], ["--n", "-2"], ["--ast-n", "0"], ["--samples", "0"]])
def test_parse_args_rejects_non_positive_values(argv):
    from copilot.evaluate import parse_args

    with pytest.raises(SystemExit):
        parse_args(argv)


SOURCE_WITH_STRINGS = '''def f(x):
    """A docstring that spans
    several lines, with words(like) code = in it."""
    y = x + 1  # an inline comment with (brackets
    s = "a string, with = signs" + f"{y} and (more)"
    return y
''' * 3


def test_non_code_spans_find_strings_fstrings_and_comments():
    from copilot.evaluate import in_non_code, non_code_spans

    spans = non_code_spans(SOURCE_WITH_STRINGS)
    assert in_non_code(spans, 3, 10)        # inside the multi-line docstring
    assert in_non_code(spans, 4, 30)        # inside the inline comment
    assert in_non_code(spans, 5, 12)        # inside "a string"
    assert in_non_code(spans, 5, 46)        # inside the f-string
    assert not in_non_code(spans, 4, 4)     # `y = x + 1` is code
    assert not in_non_code(spans, 5, 8)     # right before the string: code
    assert non_code_spans('x = """never closed\n') is None


@pytest.mark.parametrize("unit", ["token", "char"])
def test_sample_positions_skip_strings_and_comments(unit):
    from copilot.evaluate import in_non_code, non_code_spans, sample_positions

    spans = non_code_spans(SOURCE_WITH_STRINGS)
    pairs = sample_positions([SOURCE_WITH_STRINGS], 200, seed=1, unit=unit)
    assert len(pairs) == 200
    for prefix, rest in pairs:
        line_no = prefix.count("\n") + 1
        col = len(prefix) - (prefix.rfind("\n") + 1)
        assert not in_non_code(spans, line_no, col), (prefix[-30:], rest)
        assert SOURCE_WITH_STRINGS.startswith(prefix + rest)

