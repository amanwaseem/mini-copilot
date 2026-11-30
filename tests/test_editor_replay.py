"""Scripted coding session (copilot/editor_replay.py)."""

from types import SimpleNamespace

import pytest

from copilot.editor_replay import SCRIPT, first_token_right, format_stats, mid_word, session_stats


def test_first_token_right():
    assert first_token_right(" in range(0)", " in range(len(items)):")
    assert first_token_right("open(os.path.", "open(path) as f:")
    assert not first_token_right(" =[0, 0,", "oad_config(path):")
    assert not first_token_right("", "x = 1")


def test_mid_word():
    assert mid_word("def l")
    assert mid_word("self.counts_")
    assert not mid_word("def ")
    assert not mid_word("foo(")
    assert not mid_word("")


def _event(accepted=False, mid=False, first=False, ok=True):
    return {"accepted": accepted, "mid_word": mid, "first_token_right": first, "syntax_ok": ok}


def test_session_stats_counts():
    events = [_event(mid=True), _event(first=True, accepted=True), _event(ok=False), _event(first=True)]
    s = session_stats("word", 8, events, keys=90, chars=100, seconds=[0.001, 0.003])
    assert (s["shown"], s["accepted"], s["mid_word"], s["at_boundary"]) == (4, 1, 1, 3)
    assert (s["first_token_right"], s["syntax_breaking"]) == (2, 1)
    assert s["mean_ms"] == pytest.approx(2.0)
    assert s["max_ms"] == pytest.approx(3.0)


def test_format_stats_table():
    s = session_stats("ast", 4, [_event(first=True)], keys=5, chars=5, seconds=[0.01])
    table = format_stats([s])
    assert table.splitlines()[0].startswith("| Model | n | Shown |")
    assert "| ast | 4 | 1 | 0 (0%) | 1 / 1 (100%) |" in table


def test_format_stats_no_suggestions():
    s = session_stats("word", 2, [], keys=3, chars=3, seconds=[])
    assert "| word | 2 | 0 | 0 (-) | 0 / 0 (-) |" in format_stats([s])


def test_script_is_valid_python():
    compile(SCRIPT, "<script>", "exec")


# ---------- with a real Tk window (skipped without a display) ----------

tk = pytest.importorskip("tkinter")


@pytest.fixture
def editor(corpus, tmp_path):
    from copilot.editor import Editor, ModelCache
    from copilot.editor_log import SuggestionLog, summarize

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"no display: {exc}")
    root.withdraw()
    cache = ModelCache(lambda: SimpleNamespace(train_sources=corpus * 3))
    log_path = tmp_path / "log.csv"
    ed = Editor(root, cache, {"word": 3, "ast": 3}, "word", SuggestionLog(log_path))
    yield SimpleNamespace(editor=ed, root=root, summary=lambda: summarize(log_path))
    root.destroy()


def test_replay_types_the_script_and_logs_every_suggestion(editor):
    script = "import os\nimport sys\n\n\ndef main():\n    return 0\n"
    seen = []
    from copilot.editor_replay import replay

    s = replay(editor.editor, editor.root, script, on_suggestion=lambda e: seen.append(e) or False)
    assert editor.editor.text.get("1.0", "end-1c") == script
    assert s["shown"] == len(s["events"]) == len(seen) > 0
    assert s["keys"] + sum(len(e["suggestion"]) for e in s["events"] if e["accepted"]) == len(script)
    (row,) = editor.summary()
    assert row["shown"] == s["shown"]
    assert row["accepted"] == s["accepted"]
    assert row["accepted"] + row["dismissed"] == row["shown"]


def test_replay_on_suggestion_stops_after_true(editor):
    from copilot.editor_replay import replay

    calls = []

    def once(event):
        calls.append(event)
        return True

    replay(editor.editor, editor.root, "import os\nimport sys\n", on_suggestion=once)
    assert len(calls) == 1
