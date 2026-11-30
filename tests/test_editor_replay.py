"""Scripted coding session (copilot/editor_replay.py)."""

import json
from types import SimpleNamespace

import pytest

# editor_replay drives a Tk window, so it can't be imported without tkinter
tk = pytest.importorskip("tkinter")

from copilot import editor_replay  # noqa: E402
from copilot.editor_replay import (SCRIPT, dump_sessions, first_token_right, format_stats,  # noqa: E402
                                   mid_word, replay, session_stats)

CLASS = "class Counter:\n    def __init__(self):\n        self.counts = {}\n"


@pytest.mark.parametrize("prefix, suggestion, rest", [
    ("for i", " in range(0)", " in range(len(items)):"),
    ("    with open", "(os.path", "(path) as f:"),
    ("def load_config(path)", ":", ":\n    with"),
    ("x = d.get(item, 0) +", " 1", " 1\n"),
    (CLASS + "\n", "    def add(", "    def add(self, item):"),
])
def test_first_token_right(prefix, suggestion, rest):
    assert first_token_right(prefix, suggestion, rest)


@pytest.mark.parametrize("prefix, suggestion, rest", [
    ("x = d.get(item, 0) +", " 0", " 1\n"),                    # a different number
    (CLASS, "def test_x(self):", "\n    def add(self, item):"),  # right keyword, wrong line and indent
    (CLASS + "\n", "def add(", "    def add(self, item):"),    # right keyword, wrong indent
    ("for i", " =[0, 0,", " in range(3):"),
    ("x", "", " = 1"),
])
def test_first_token_wrong(prefix, suggestion, rest):
    assert not first_token_right(prefix, suggestion, rest)


def test_mid_word():
    assert mid_word("def l", "oad_config(path):")
    assert mid_word("x = 1", "0")
    assert not mid_word("for i", " in range(3):")      # `i` is a whole name
    assert not mid_word("get(item, 0", ") + 1")
    assert not mid_word("def ", "f():")
    assert not mid_word("", "x")
    assert not mid_word("x", "")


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
    assert "Time per key" in table.splitlines()[0]
    assert "| ast | 4 | 1 | 0 (0%) | 1 / 1 (100%) |" in table


def test_format_stats_no_suggestions():
    s = session_stats("word", 2, [], keys=3, chars=3, seconds=[])
    assert "| word | 2 | 0 | 0 (-) | 0 / 0 (-) |" in format_stats([s])


def test_dump_sessions_one_line_per_suggestion():
    events = [{"pos": 1, "suggestion": "a\nb"}, {"pos": 2, "suggestion": ")"}]
    sessions = [session_stats("word", 8, [], 1, 1, [0.0]) | {"events": events},
                session_stats("ast", 4, [], 1, 1, [0.0])]
    text = dump_sessions(sessions)
    assert json.loads(text) == sessions
    assert sum('"pos"' in line for line in text.splitlines()) == 2


def test_script_is_valid_python():
    compile(SCRIPT, "<script>", "exec")


def test_existing_log_needs_force(tmp_path):
    log = tmp_path / "log.csv"
    log.write_text("time,model,n,event,suggestion\n")
    with pytest.raises(SystemExit):
        editor_replay.main(["--log", str(log), "--out", str(tmp_path / "s.json")])
    assert log.exists()


def test_screenshots_only_on_macos(tmp_path, monkeypatch):
    monkeypatch.setattr(editor_replay.sys, "platform", "linux")
    with pytest.raises(SystemExit):
        editor_replay.main(["--screenshots", str(tmp_path), "--log", str(tmp_path / "log.csv")])


# ---------- with a real Tk window (skipped without a display) ----------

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
    s = replay(editor.editor, editor.root, script, on_suggestion=lambda e: seen.append(e) or False)
    assert editor.editor.text.get("1.0", "end-1c") == script
    assert s["shown"] == len(s["events"]) == len(seen) > 0
    assert s["keys"] + sum(len(e["suggestion"]) for e in s["events"] if e["accepted"]) == len(script)
    (row,) = editor.summary()
    assert row["shown"] == s["shown"]
    assert row["accepted"] == s["accepted"]
    assert row["accepted"] + row["dismissed"] == row["shown"]


def test_replay_on_suggestion_stops_after_true(editor):
    calls = []

    def once(event):
        calls.append(event)
        return True

    replay(editor.editor, editor.root, "import os\nimport sys\n", on_suggestion=once)
    assert len(calls) == 1
