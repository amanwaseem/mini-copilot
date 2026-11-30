import argparse

import pytest

from copilot.editor import FALLBACK_BEST_N, ModelCache, best_n, is_passive_key, parse_model_spec
from copilot.editor_log import SuggestionLog, format_summary, summarize


def test_log_writes_header_once_and_appends(tmp_path):
    path = tmp_path / "sub" / "log.csv"
    SuggestionLog(path).record("word", 4, "shown", "os")
    SuggestionLog(path).record("word", 4, "accepted", "os")  # reopening keeps old rows
    lines = path.read_text().splitlines()
    assert lines[0] == "time,model,n,event,suggestion"
    assert len(lines) == 3


def test_log_rejects_unknown_event(tmp_path):
    with pytest.raises(ValueError):
        SuggestionLog(tmp_path / "log.csv").record("word", 4, "clicked", "x")


def test_summarize_acceptance_rate_per_model(tmp_path):
    log = SuggestionLog(tmp_path / "log.csv")
    for event in ["shown", "accepted", "shown", "dismissed", "shown", "accepted", "shown", "dismissed"]:
        log.record("word", 4, event, "import os")
    log.record("ast", 4, "shown", 'print(",")')  # commas and quotes must survive CSV
    log.record("ast", 4, "dismissed", 'print(",")')
    rows = {r["model"]: r for r in summarize(log.path)}
    assert rows["word"]["shown"] == 4 and rows["word"]["accepted"] == 2
    assert rows["word"]["acceptance_rate"] == 0.5
    assert rows["ast"]["acceptance_rate"] == 0.0 and rows["ast"]["dismissed"] == 1


def test_summarize_model_with_nothing_shown(tmp_path):
    log = SuggestionLog(tmp_path / "log.csv")
    log.record("letter", 6, "dismissed", "ort")
    (row,) = summarize(log.path)
    assert row["shown"] == 0 and row["acceptance_rate"] == 0.0


def test_format_summary_is_a_markdown_table(tmp_path):
    log = SuggestionLog(tmp_path / "log.csv")
    log.record("word", 4, "shown", "os")
    log.record("word", 4, "accepted", "os")
    table = format_summary(summarize(log.path))
    assert table.splitlines()[0].startswith("| Model |")
    assert "| word | 4 | 1 | 1 | 0 | 100% |" in table


def test_best_n_reads_best_settings(tmp_path):
    path = tmp_path / "best_settings.csv"
    path.write_text("model,n,accuracy\nword,7,0.3\nletter,9,0.6\n")
    assert best_n(path) == {**FALLBACK_BEST_N, "word": 7, "letter": 9}
    assert best_n(tmp_path / "missing.csv") == FALLBACK_BEST_N


def test_best_n_ignores_damaged_rows(tmp_path):
    path = tmp_path / "best_settings.csv"
    path.write_text("model,n\nword,\nast,x\nletter,0\ngpt,3\n")
    assert best_n(path) == FALLBACK_BEST_N


def test_parse_model_spec():
    defaults = {"letter": 6, "word": 4, "ast": 5}
    assert parse_model_spec("ast:3", defaults) == ("ast", 3)
    assert parse_model_spec("ast", defaults) == ("ast", 5)
    with pytest.raises(argparse.ArgumentTypeError):
        parse_model_spec("gpt:3", defaults)
    with pytest.raises(argparse.ArgumentTypeError):
        parse_model_spec("word:x", defaults)
    with pytest.raises(argparse.ArgumentTypeError):
        parse_model_spec("ast:0", defaults)


@pytest.mark.parametrize("keysym", ["Shift_L", "Control_R", "Alt_L", "Meta_L", "Super_R", "Caps_Lock", "Tab"])
def test_modifier_keys_are_passive(keysym):
    assert is_passive_key(keysym)


@pytest.mark.parametrize("keysym", ["a", "space", "BackSpace", "Left", "Return", "parenleft"])
def test_editing_and_navigation_keys_are_not_passive(keysym):
    assert not is_passive_key(keysym)


def test_model_cache_loads_dataset_once_and_trains_each_model_once(corpus):
    loads = []

    class FakeDataset:
        train_sources = corpus

    def load():
        loads.append(1)
        return FakeDataset()

    cache = ModelCache(load)
    assert not cache.is_trained("word", 3)
    word = cache.get("word", 3)
    assert cache.get("word", 3) is word
    assert cache.get("letter", 4) is not word
    assert cache.is_trained("letter", 4)
    assert len(loads) == 1
