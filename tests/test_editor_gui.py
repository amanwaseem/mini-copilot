"""Editor behaviour with a real Tk window; skipped where no display is available (CI)."""

from types import SimpleNamespace

import pytest

from copilot.editor import Editor, ModelCache
from copilot.editor_log import SuggestionLog, summarize

tk = pytest.importorskip("tkinter")


@pytest.fixture
def root():
    try:
        r = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"no display: {exc}")
    r.withdraw()
    yield r
    try:
        r.destroy()
    except tk.TclError:
        pass  # already destroyed by the test


@pytest.fixture
def editor(root, corpus, tmp_path):
    cache = ModelCache(lambda: SimpleNamespace(train_sources=corpus * 3))
    log = SuggestionLog(tmp_path / "log.csv")
    return Editor(root, cache, {"letter": 4, "word": 3, "ast": 3}, "word", log)


def _show_suggestion(ed):
    ed.text.insert("insert", "import os\nimport ")
    ed.suggest()
    assert ed.suggestion


def _events(ed):
    return {r["model"]: r for r in summarize(ed.log.path)}


def test_tab_accepts_and_logs(editor):
    _show_suggestion(editor)
    editor.accept()
    assert "ghost" not in editor.text.tag_names("1.0 lineend")
    row = _events(editor)["word"]
    assert (row["shown"], row["accepted"], row["dismissed"]) == (1, 1, 0)


def test_modifier_key_release_keeps_the_suggestion(editor):
    _show_suggestion(editor)
    shown = editor.suggestion
    for keysym in ("Meta_L", "Alt_L", "Caps_Lock"):
        editor.on_key(SimpleNamespace(keysym=keysym))
    assert editor.suggestion == shown
    assert _events(editor)["word"]["dismissed"] == 0


def test_typing_dismisses_the_suggestion(editor):
    _show_suggestion(editor)
    editor.on_key(SimpleNamespace(keysym="a"))
    assert editor.suggestion == ""
    assert _events(editor)["word"]["dismissed"] == 1


def test_switch_model_from_menu(editor, root):
    editor.switch_model("letter")
    assert editor.model.name == "letter" and editor.model_var.get() == "letter"
    assert "letter" in root.title()


def test_failed_switch_keeps_the_current_model(editor, root):
    def broken(name, n):
        raise RuntimeError("parso missing")

    editor.cache.get = broken
    editor.switch_model("ast")
    assert editor.model.name == "word"
    assert editor.model_var.get() == "word"
    assert "word" in root.title()
    assert "Could not load ast model" in editor.status.cget("text")


def test_closing_the_window_logs_a_visible_suggestion_as_dismissed(editor):
    _show_suggestion(editor)
    editor.close()
    row = _events(editor)["word"]
    assert row["shown"] == row["accepted"] + row["dismissed"] == 1


def test_finish_logs_a_suggestion_left_when_the_app_quits(editor):
    # Cmd+Q or Ctrl+C: the window is gone without close() being called
    _show_suggestion(editor)
    editor.finish()
    editor.finish()  # running twice must not log twice
    row = _events(editor)["word"]
    assert (row["shown"], row["dismissed"]) == (1, 1)
