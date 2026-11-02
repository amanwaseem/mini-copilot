"""Tkinter text editor with live code suggestions.

Usage:
    python -m copilot.editor --model word --n 4

Type Python code; the suggestion for the cursor position appears in grey.
Press Tab to accept it, Esc to dismiss it.
"""

import argparse
import tkinter as tk
from tkinter import filedialog

from .data.dataset import load_dataset
from .models import AstModel, LetterModel, WordModel

MODELS = {"letter": LetterModel, "word": WordModel, "ast": AstModel}
DELAY_MS = 150  # wait for the user to pause typing before predicting


class Editor:
    def __init__(self, root: tk.Tk, model):
        self.root = root
        self.model = model
        self.suggestion = ""
        self._job = None

        root.title(f"Mini Co-Pilot ({model.name} model, n={model.n})")
        menu = tk.Menu(root)
        filemenu = tk.Menu(menu, tearoff=0)
        filemenu.add_command(label="Open...", command=self.open_file)
        filemenu.add_command(label="Save as...", command=self.save_file)
        menu.add_cascade(label="File", menu=filemenu)
        root.config(menu=menu)

        self.text = tk.Text(root, font=("Courier New", 13), undo=True, wrap="none")
        self.text.pack(fill="both", expand=True)
        self.text.tag_configure("ghost", foreground="#9a9a9a")
        self.status = tk.Label(root, anchor="w", text="Tab: accept   Esc: dismiss")
        self.status.pack(fill="x")

        self.text.bind("<KeyRelease>", self.on_key)
        self.text.bind("<Tab>", self.accept)
        self.text.bind("<Escape>", lambda e: self.clear_ghost())
        self.text.focus_set()

    # ---------- suggestions ----------
    def on_key(self, event):
        if event.keysym in ("Tab", "Escape", "Shift_L", "Shift_R", "Control_L", "Control_R"):
            return
        self.clear_ghost()
        if self._job:
            self.root.after_cancel(self._job)
        self._job = self.root.after(DELAY_MS, self.suggest)

    def suggest(self):
        prefix = self.text.get("1.0", "insert")
        try:
            completion = self.model.complete(prefix)
        except Exception as exc:  # never let a model error kill the editor
            self.status.config(text=f"model error: {exc}")
            return
        if self.model.name != "letter" and prefix and not prefix[-1].isspace() and completion:
            completion = " " + completion
        if completion.strip():
            self.suggestion = completion
            self.text.insert("insert", completion, "ghost")
            self.text.mark_set("insert", f"insert-{len(completion)}c")

    def clear_ghost(self):
        ranges = self.text.tag_ranges("ghost")
        if ranges:
            self.text.delete(ranges[0], ranges[-1])
        self.suggestion = ""

    def accept(self, event=None):
        if not self.suggestion:
            self.text.insert("insert", "    ")
            return "break"
        ranges = self.text.tag_ranges("ghost")
        if ranges:
            self.text.tag_remove("ghost", ranges[0], ranges[-1])
            self.text.mark_set("insert", ranges[-1])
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
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, default="word")
    parser.add_argument("--n", type=int, default=4)
    args = parser.parse_args()

    print("Training model on the downloaded projects...")
    ds = load_dataset()
    model = MODELS[args.model](n=args.n).fit(ds.train_sources)
    root = tk.Tk()
    root.geometry("900x600")
    Editor(root, model)
    root.mainloop()


if __name__ == "__main__":
    main()
