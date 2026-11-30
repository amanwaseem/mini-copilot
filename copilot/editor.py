"""Tkinter text editor with live code suggestions.

Usage:
    python -m copilot.editor                                  # word model, the evaluation's best
    python -m copilot.editor --model word --n 4               # a specific model
    python -m copilot.editor --compare ast:4 --log results/editor_log.csv

Type Python code; the suggestion for the cursor position appears in grey.
Press Tab to accept it, Esc to dismiss it. Switch models with the Model menu:
each model is trained the first time it is selected and then kept in memory.
--compare trains a second model at startup so switching to it is instant, and
--log records every suggestion shown / accepted / dismissed (summarize the log
with `python -m copilot.editor_log <log.csv>`).
"""

import argparse
import csv
import tkinter as tk
from pathlib import Path
from tkinter import filedialog

from .data.dataset import load_dataset
from .editor_log import SuggestionLog
from .models import AstModel, LetterModel, WordModel
from .tokenizer import join_completion

MODELS = {"letter": LetterModel, "word": WordModel, "ast": AstModel}
DELAY_MS = 150  # wait for the user to pause typing before predicting
BEST_SETTINGS = Path(__file__).resolve().parents[1] / "results" / "best_settings.csv"
# used when results/best_settings.csv is missing (best n per model from the evaluation)
FALLBACK_BEST_N = {"letter": 10, "word": 8, "ast": 4}
# the best model in the evaluation (README, "Best model"); its n comes from best_settings.csv
DEFAULT_MODEL = "word"


# key releases that don't change the text or move the cursor, so they must not
# dismiss the suggestion (modifiers, lock keys)
IGNORED_KEYS = {"Tab", "Escape", "Caps_Lock", "Num_Lock", "Scroll_Lock"}


def is_passive_key(keysym: str) -> bool:
    """Shift_L, Control_R, Alt_L, Meta_L, Super_R, ... and lock keys."""
    return keysym in IGNORED_KEYS or keysym.endswith(("_L", "_R"))


def best_n(path: Path = BEST_SETTINGS) -> dict[str, int]:
    """Best n per model, from the evaluation's best_settings.csv if present.

    Rows that can't be read (unknown model, n missing or < 1) are ignored, so
    a damaged file falls back to the built-in defaults instead of crashing.
    """
    out = dict(FALLBACK_BEST_N)
    if path.exists():
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                try:
                    n = int(row.get("n") or "")
                except ValueError:
                    continue
                if row.get("model") in MODELS and n >= 1:
                    out[row["model"]] = n
    return out


def positive_int(value: str) -> int:
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"n must be an integer, got {value!r}") from None
    if n < 1:
        raise argparse.ArgumentTypeError(f"n must be >= 1, got {n}")
    return n


def parse_model_spec(spec: str, defaults: dict[str, int]) -> tuple[str, int]:
    """'word:5' -> ('word', 5); 'ast' -> ('ast', best n for ast)."""
    name, _, n = spec.partition(":")
    if name not in MODELS:
        raise argparse.ArgumentTypeError(f"unknown model {name!r}, choose from {', '.join(MODELS)}")
    return name, positive_int(n) if n else defaults[name]


class ModelCache:
    """Trains each (model, n) once, on a dataset loaded once."""

    def __init__(self, load=load_dataset):
        self._load = load
        self._sources: list[str] | None = None
        self._models: dict[tuple[str, int], object] = {}

    def is_trained(self, name: str, n: int) -> bool:
        return (name, n) in self._models

    def get(self, name: str, n: int):
        if (name, n) not in self._models:
            if self._sources is None:
                self._sources = self._load().train_sources
            self._models[(name, n)] = MODELS[name](n=n).fit(self._sources)
        return self._models[(name, n)]


class Editor:
    def __init__(self, root: tk.Tk, cache: ModelCache, settings: dict[str, int],
                 initial: str, log: SuggestionLog | None = None):
        self.root = root
        self.cache = cache
        self.settings = settings  # model name -> n used for it
        self.log = log
        self.suggestion = ""
        self._job = None
        self.model = cache.get(initial, settings[initial])

        menu = tk.Menu(root)
        filemenu = tk.Menu(menu, tearoff=0)
        filemenu.add_command(label="Open...", command=self.open_file)
        filemenu.add_command(label="Save as...", command=self.save_file)
        menu.add_cascade(label="File", menu=filemenu)
        self.model_var = tk.StringVar(value=initial)
        modelmenu = tk.Menu(menu, tearoff=0)
        for name, n in settings.items():
            modelmenu.add_radiobutton(label=f"{name} (n={n})", value=name, variable=self.model_var,
                                      command=lambda name=name: self.switch_model(name))
        menu.add_cascade(label="Model", menu=modelmenu)
        root.config(menu=menu)

        self.text = tk.Text(root, font=("Courier New", 13), undo=True, wrap="none")
        self.text.pack(fill="both", expand=True)
        self.text.tag_configure("ghost", foreground="#9a9a9a")
        self.status = tk.Label(root, anchor="w")
        self.status.pack(fill="x")
        self._update_title()

        self.text.bind("<KeyRelease>", self.on_key)
        self.text.bind("<Tab>", self.accept)
        self.text.bind("<Escape>", lambda e: self.clear_ghost())
        self.text.focus_set()
        root.protocol("WM_DELETE_WINDOW", self.close)

    def close(self):
        """Log a suggestion still showing as dismissed, then quit."""
        self.clear_ghost()
        self.root.destroy()

    def finish(self):
        """Log a suggestion still showing as dismissed, after the window is gone
        (Cmd+Q, Ctrl+C in the terminal): only the log is touched, not widgets."""
        self._record("dismissed")
        self.suggestion = ""

    def _update_title(self):
        self.root.title(f"Mini Co-Pilot ({self.model.name} model, n={self.model.n})")
        self.status.config(text=f"{self.model.name} model, n={self.model.n}   "
                                "Tab: accept   Esc: dismiss   Model menu: switch model")

    def switch_model(self, name: str):
        n = self.settings[name]
        self.clear_ghost()
        if not self.cache.is_trained(name, n):
            self.status.config(text=f"Training {name} model (n={n})...")
            self.root.config(cursor="watch")
            self.root.update_idletasks()
        try:
            self.model = self.cache.get(name, n)
        except Exception as exc:  # keep the current model and say why
            self.model_var.set(self.model.name)
            self._update_title()
            self.status.config(text=f"Could not load {name} model: {exc}")
            return
        finally:
            self.root.config(cursor="")
        self.model_var.set(self.model.name)
        self._update_title()

    def _record(self, event: str):
        if self.log and self.suggestion:
            self.log.record(self.model.name, self.model.n, event, self.suggestion)

    # ---------- suggestions ----------
    def on_key(self, event):
        if is_passive_key(event.keysym):
            return
        self.clear_ghost()
        if self._job:
            self.root.after_cancel(self._job)
        self._job = self.root.after(DELAY_MS, self.suggest)

    def suggest(self):
        self._job = None
        self.clear_ghost()
        prefix = self.text.get("1.0", "insert")
        try:
            completion = self.model.complete(prefix)
        except Exception as exc:  # never let a model error kill the editor
            self.status.config(text=f"model error: {exc}")
            return
        completion = join_completion(prefix, completion, word_level=self.model.name != "letter")
        if completion.strip():
            self.suggestion = completion
            self.text.insert("insert", completion, "ghost")
            self.text.mark_set("insert", f"insert-{len(completion)}c")
            self._record("shown")

    def clear_ghost(self):
        ranges = self.text.tag_ranges("ghost")
        if ranges:
            self.text.delete(ranges[0], ranges[-1])
        self._record("dismissed")
        self.suggestion = ""

    def accept(self, event=None):
        if not self.suggestion:
            self.text.insert("insert", "    ")
            return "break"
        ranges = self.text.tag_ranges("ghost")
        if ranges:
            self.text.tag_remove("ghost", ranges[0], ranges[-1])
            self.text.mark_set("insert", ranges[-1])
        self._record("accepted")
        self.suggestion = ""
        return "break"

    # ---------- files ----------
    def open_file(self):
        path = filedialog.askopenfilename(filetypes=[("Python", "*.py"), ("All files", "*")])
        if path:
            self.clear_ghost()
            with open(path, encoding="utf-8") as f:
                self.text.delete("1.0", "end")
                self.text.insert("1.0", f.read())

    def save_file(self):
        path = filedialog.asksaveasfilename(defaultextension=".py")
        if path:
            self.clear_ghost()
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.text.get("1.0", "end-1c"))


def main() -> None:
    settings = best_n()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, default=DEFAULT_MODEL)
    parser.add_argument("--n", type=positive_int, help="n for --model (default: its best n from the evaluation)")
    parser.add_argument("--compare", type=lambda s: parse_model_spec(s, settings), metavar="MODEL[:N]",
                        help="second model to train at startup, e.g. ast:4")
    parser.add_argument("--log", type=Path, help="CSV file to record suggestions shown / accepted / dismissed")
    args = parser.parse_args()
    if args.compare and args.compare[0] == args.model:
        parser.error("--compare must name a different model than --model (the Model menu has one entry per model)")

    if args.n is not None:
        settings[args.model] = args.n
    cache = ModelCache()
    print(f"Training {args.model} model (n={settings[args.model]}) on the downloaded projects...")
    cache.get(args.model, settings[args.model])
    if args.compare:
        name, n = args.compare
        settings[name] = n
        print(f"Training {name} model (n={n}) for comparison...")
        cache.get(name, n)

    root = tk.Tk()
    root.geometry("900x600")
    editor = Editor(root, cache, settings, args.model, SuggestionLog(args.log) if args.log else None)
    if root.tk.call("tk", "windowingsystem") == "aqua":
        root.createcommand("::tk::mac::Quit", editor.close)  # Cmd+Q / app menu on macOS
    try:
        root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        editor.finish()


if __name__ == "__main__":
    main()
