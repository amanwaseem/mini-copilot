"""Scripted coding session: type the coding-experience tasks into the real editor.

The editor is driven key by key with the three tasks from
docs/coding_experience.md. After every key the editor's own `suggest()` runs,
which is what happens in normal use when the typist pauses (150 ms). The
simulated typist presses Tab only when the grey suggestion is exactly what they
were about to type, and otherwise keeps typing, which dismisses it. Every
suggestion is logged like a manual session, so the same summary applies:

    python -m copilot.editor_replay --log results/editor_session_log.csv
    python -m copilot.editor_log results/editor_session_log.csv

On top of the log, the session reports per model: how many suggestions came
mid-word (halfway through typing a name), how often the first token of a
suggestion made between tokens was right (including its line and indentation),
how many suggestions break the syntax, keystrokes saved, and the time the editor
takes per key. With --screenshots (macOS) the editor window, and only that
window, is captured once per model, as DIR/<model>_model.png.
"""

import argparse
import json
import subprocess
import sys
import time
import tkinter as tk
from pathlib import Path

from .editor import MODELS, Editor, ModelCache, best_n
from .editor_log import SuggestionLog
from .syntax import is_valid
from .tokenizer import DEDENT, INDENT, NEWLINE, word_tokens

TASKS = [
    '''import json


def load_config(path):
    with open(path) as f:
        return json.load(f)
''',
    '''

class Counter:
    def __init__(self):
        self.counts = {}

    def add(self, item):
        self.counts[item] = self.counts.get(item, 0) + 1

    def most_common(self, k):
        return sorted(self.counts.items(), key=lambda kv: kv[1], reverse=True)[:k]
''',
    '''

def summarize(items):
    for i in range(len(items)):
        print(i, items[i])
    for i, item in enumerate(items):
        if item is None:
            return i
    return [str(item) for item in items if item]
''',
]
SCRIPT = "".join(TASKS)


_LAYOUT = (NEWLINE, INDENT, DEDENT)


def _next_token(prefix: str, text: str, start: int) -> list[str]:
    """The first real token after `prefix` in `prefix + text`, with the
    line-break and indentation tokens before it."""
    out = []
    for tok in word_tokens(prefix + text, collapse_literals=False)[start:]:
        out.append(tok)
        if tok not in _LAYOUT:
            return out
    return []


def first_token_right(prefix: str, suggestion: str, rest: str) -> bool:
    """Is the first token of `suggestion` the next token the script types?

    The token has to be the same literal (a `0` is not a `1`) and come on the
    same line with the same indentation (a `def` at column 0 is not the
    indented `def` of the next method).
    """
    base = word_tokens(prefix, collapse_literals=False)
    while base and base[-1] == DEDENT:  # tokenize closes open blocks at the end of the text
        base.pop()
    want = _next_token(prefix, suggestion, len(base))
    return bool(want) and want == _next_token(prefix, rest, len(base))


def _word_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def mid_word(prefix: str, rest: str) -> bool:
    """Is the cursor halfway through a name or number (`def lo|ad_config`)?"""
    return bool(prefix and rest) and _word_char(prefix[-1]) and _word_char(rest[0])


def replay(editor: Editor, root: tk.Misc, script: str = SCRIPT, on_suggestion=None) -> dict:
    """Type `script` into `editor` and return the session statistics.

    `on_suggestion(event)` is called while each suggestion is on screen; it
    may return True once it has done what it wanted (e.g. take a screenshot)
    so it is not called again.
    """
    editor.clear_ghost()
    editor.text.delete("1.0", "end")
    events, keys, i, seconds = [], 0, 0, []  # seconds: time the editor took per key
    while i < len(script):
        editor.clear_ghost()  # typing over a suggestion dismisses it
        editor.text.insert("insert", script[i])
        editor.text.see("insert")
        i += 1
        keys += 1
        root.update_idletasks()
        prefix = editor.text.get("1.0", "insert")
        start = time.perf_counter()
        editor.suggest()
        seconds.append(time.perf_counter() - start)
        suggestion = editor.suggestion
        if not suggestion:
            continue
        rest = script[i:]
        inside = mid_word(prefix, rest)
        event = {"pos": i, "prefix_tail": prefix[-40:], "suggestion": suggestion,
                 "accepted": rest.startswith(suggestion), "mid_word": inside,
                 "first_token_right": not inside and first_token_right(prefix, suggestion, rest),
                 "syntax_ok": is_valid(prefix, suggestion)}
        events.append(event)
        if on_suggestion and on_suggestion(event):
            on_suggestion = None
        if event["accepted"]:
            editor.accept()
            i += len(suggestion)
        root.update_idletasks()
    editor.clear_ghost()
    typed = editor.text.get("1.0", "end-1c")
    if typed != script:
        raise RuntimeError("the replayed text differs from the script")
    return session_stats(editor.model.name, editor.model.n, events, keys, len(script), seconds)


def session_stats(model: str, n: int, events: list[dict], keys: int, chars: int,
                  seconds: list[float]) -> dict:
    at_boundary = [e for e in events if not e["mid_word"]]
    return {
        "model": model, "n": n,
        "shown": len(events),
        "accepted": sum(e["accepted"] for e in events),
        "mid_word": len(events) - len(at_boundary),
        "at_boundary": len(at_boundary),
        "first_token_right": sum(e["first_token_right"] for e in at_boundary),
        "syntax_breaking": sum(not e["syntax_ok"] for e in events),
        "keys": keys, "chars": chars,
        "mean_ms": 1000 * sum(seconds) / len(seconds) if seconds else 0.0,
        "max_ms": 1000 * max(seconds) if seconds else 0.0,
        "events": events,
    }


def format_stats(sessions: list[dict]) -> str:
    """Markdown table of the session statistics."""
    def pct(a, b):
        return f"{a / b:.0%}" if b else "-"
    lines = ["| Model | n | Shown | Mid-word | First token right (at token start) | Exactly right "
             "| Breaks syntax | Keys typed | Time per key |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in sessions:
        lines.append(
            f"| {s['model']} | {s['n']} | {s['shown']} | {s['mid_word']} ({pct(s['mid_word'], s['shown'])}) "
            f"| {s['first_token_right']} / {s['at_boundary']} ({pct(s['first_token_right'], s['at_boundary'])}) "
            f"| {s['accepted']} ({pct(s['accepted'], s['shown'])}) "
            f"| {s['syntax_breaking']} ({pct(s['syntax_breaking'], s['shown'])}) "
            f"| {s['keys']} of {s['chars']} | {s['mean_ms']:.0f} ms (max {s['max_ms']:.0f} ms) |")
    return "\n".join(lines)


def capture_window(root: tk.Misc, path: Path) -> bool:
    """Screenshot of the editor window's rectangle only (macOS `screencapture`)."""
    root.update()
    x, y, w, h = root.winfo_rootx(), root.winfo_rooty(), root.winfo_width(), root.winfo_height()
    top = max(y - 28, 0)  # include the title bar (about 28 px) if it is on screen
    rect = f"{x},{top},{w},{h + (y - top)}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)  # never mistake an old image for a new one
    res = subprocess.run(["screencapture", "-x", "-R", rect, str(path)], capture_output=True, text=True)
    return res.returncode == 0 and path.exists()


def dump_sessions(sessions: list[dict]) -> str:
    """JSON with one line per suggestion, so the file stays readable and diffable."""
    parts = []
    for s in sessions:
        head = json.dumps({k: v for k, v in s.items() if k != "events"})[:-1]
        events = ",\n".join("  " + json.dumps(e) for e in s["events"])
        parts.append(f'{head}, "events": [\n{events}\n ]}}')
    return "[\n" + ",\n".join(parts) + "\n]\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=["word", "ast"])
    parser.add_argument("--log", type=Path, default=Path("results/editor_session_log.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/editor_session.json"),
                        help="every suggestion with its outcome, as JSON")
    parser.add_argument("--screenshots", type=Path, metavar="DIR",
                        help="save one screenshot per model as DIR/<model>_model.png (macOS only)")
    parser.add_argument("--force", action="store_true", help="overwrite an existing --log file")
    args = parser.parse_args(argv)
    if args.screenshots and sys.platform != "darwin":
        parser.error("--screenshots uses macOS screencapture and only works on macOS")
    if args.log.exists():
        if not args.force:
            parser.error(f"{args.log} already exists; pass --force to replace it (one session per log)")
        args.log.unlink()
    settings = best_n()
    cache = ModelCache()
    for name in args.models:
        print(f"Training {name} model (n={settings[name]})...")
        cache.get(name, settings[name])

    root = tk.Tk()
    root.geometry("900x600+80+80")
    root.attributes("-topmost", True)  # keep the window in front for the screenshots
    editor = Editor(root, cache, settings, args.models[0], SuggestionLog(args.log))
    root.update()
    time.sleep(1)
    sessions = []
    missing = []
    for name in args.models:
        editor.switch_model(name)
        shot = None
        if args.screenshots:
            path = args.screenshots / f"{name}_model.png"
            path.unlink(missing_ok=True)

            def shot(event, path=path, after=len(TASKS[0]) + 60):
                # a suggestion in task 2 whose first token is right, so the picture is typical
                if event["pos"] > after and event["first_token_right"] and len(event["suggestion"].strip()) >= 4:
                    root.update()
                    time.sleep(0.5)
                    return capture_window(root, path)
                return False
        sessions.append(replay(editor, root, on_suggestion=shot))
        if args.screenshots and not path.exists():
            missing.append(path)
    root.destroy()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump_sessions(sessions))
    print(format_stats(sessions))
    for path in missing:
        print(f"warning: no screenshot saved for {path} (no matching suggestion, or the "
              "terminal lacks Screen Recording permission)", file=sys.stderr)


if __name__ == "__main__":
    main()
