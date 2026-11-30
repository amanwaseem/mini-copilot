"""Evaluate the letter, word and AST models.

Experiment: each sample takes a full file from the held-out test projects and
truncates it at a random cursor position. The code before the cursor is the
context; the code that actually followed is the target.

Metrics:
  * accuracy        - the first predicted token (word / AST models) or
                      character (letter model) equals the actual one
  * edit distance   - Levenshtein distance between the suggested completion and
                      the text that actually followed (lower is better)
  * syntax valid    - share of suggestions that keep the code finishable as
                      valid Python, checked by filling in the missing syntax
                      after the cursor and parsing (copilot/syntax.py)

The letter and word n-gram models are evaluated for every n from 1 to 10; the
AST model for the n values given with --ast-n.

Cursor positions are never placed inside strings, docstrings or comments.

Usage:
    python -m copilot.evaluate                          # everything, defaults below
    python -m copilot.evaluate --models word --n 1 2 3 --samples 200 --out results/quick
Writes results.csv, best_settings.csv (best n per model) and one chart per
metric to --out (default results/). The editor reads results/best_settings.csv,
so write partial runs somewhere else.
"""

import argparse
import io
import random
import tokenize
from pathlib import Path

from .data.dataset import load_dataset
from .models import AstModel, LetterModel, WordModel
from .models.letter_model import WORD_BREAKS
from .syntax import checkable, is_valid
from .tokenizer import NEWLINE, detokenize, join_completion, word_tokens

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def edit_distance(a: str, b: str) -> int:
    try:
        from nltk.metrics.distance import edit_distance as nltk_ed
        return nltk_ed(a, b)
    except ImportError:  # small pure-Python fallback
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[-1]


def _token_boundaries(line: str) -> list[int]:
    """Columns where a new token starts (word/non-word transitions, skipping spaces)."""
    cols = []
    for i, ch in enumerate(line.rstrip()):
        if ch.isspace():
            continue
        prev = line[i - 1] if i else " "
        if prev.isspace() or (prev.isalnum() or prev == "_") != (ch.isalnum() or ch == "_") \
                or not (ch.isalnum() or ch == "_"):
            cols.append(i)
    return cols


def non_code_spans(source: str) -> list[tuple[tuple[int, int], tuple[int, int]]] | None:
    """(start, end) positions of every string, f-string and comment in `source`.

    Positions are (line, column) with 1-based lines, as `tokenize` reports
    them. Returns None if the file can't be tokenized.
    """
    fstring_start = getattr(tokenize, "FSTRING_START", None)  # Python 3.12+
    fstring_end = getattr(tokenize, "FSTRING_END", None)
    spans, open_fstrings = [], []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type in (tokenize.STRING, tokenize.COMMENT):
                spans.append((tok.start, tok.end))
            elif fstring_start is not None and tok.type == fstring_start:
                open_fstrings.append(tok.start)
            elif fstring_end is not None and tok.type == fstring_end and open_fstrings:
                spans.append((open_fstrings.pop(), tok.end))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return None
    return spans


def in_non_code(spans, line_no: int, col: int) -> bool:
    """Is a cursor at (line_no, col) inside a string or comment?

    A cursor right before a string or comment is fine (the model can predict
    it); anywhere after its first character is not code.
    """
    pos = (line_no, col)
    return any(start < pos < end for start, end in spans)


def sample_positions(sources: list[str], k: int, seed: int = 0,
                     unit: str = "token") -> list[tuple[str, str]]:
    """(prefix, rest) pairs: full files truncated at random cursor positions.

    unit="token": cut only where a new token starts (word and AST models).
    unit="char":  cut anywhere, including mid-word (letter model).

    Cursors inside strings, f-strings, docstrings and comments are skipped:
    there the models would be predicting prose, and an open string or comment
    absorbs any prediction, so the syntax check would pass whatever was
    predicted.
    """
    rng = random.Random(seed)
    pairs = []
    candidates = [s for s in sources if len(s) > 200]
    spans_cache: dict[int, list | None] = {}
    while candidates and len(pairs) < k:
        idx = rng.randrange(len(candidates))
        src = candidates[idx]
        if idx not in spans_cache:
            spans_cache[idx] = non_code_spans(src)
        spans = spans_cache[idx]
        if spans is None:  # can't tell code from strings in this file
            continue
        lines = io.StringIO(src).readlines()  # same line numbering as tokenize
        li = rng.randrange(len(lines))
        line = lines[li]
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        start = len(line) - len(line.lstrip())
        if unit == "token":
            cols = [c for c in _token_boundaries(line) if c > start]
        else:
            cols = list(range(start, len(line.rstrip())))
        cols = [c for c in cols if not in_non_code(spans, li + 1, c)]
        if not cols:
            continue
        ci = rng.choice(cols)
        prefix = "".join(lines[:li]) + line[:ci]
        rest = line[ci:].rstrip("\n")
        pairs.append((prefix, rest))
    return pairs


def actual_word_tail(rest: str) -> str:
    out = []
    for ch in rest:
        if ch in WORD_BREAKS:
            break
        out.append(ch)
    return "".join(out)


def evaluate_model(model, pairs: list[tuple[str, str]], check_syntax: bool = True) -> dict:
    correct, dist, n = 0, 0, 0
    valid, judged = 0, 0
    for prefix, rest in pairs:
        if model.name == "letter":
            target = actual_word_tail(rest)
            if not target:
                continue
            completion = model.complete(prefix)
            correct += int(completion[:1] == target[:1])
            dist += edit_distance(completion, target)
        else:
            # cut at a token boundary so "next token" is well defined
            rest_tokens = [t for t in word_tokens(rest.lstrip()) if t != NEWLINE][:6]
            if not rest_tokens:
                continue
            pred_tokens = model.complete_tokens(prefix)[:6]
            correct += int(bool(pred_tokens) and pred_tokens[0] == rest_tokens[0])
            dist += edit_distance(detokenize(pred_tokens), detokenize(rest_tokens))
            # the text the editor would insert (spacing as in copilot/editor.py)
            completion = join_completion(prefix, detokenize(pred_tokens), word_level=True)
        n += 1
        if check_syntax and completion and checkable(prefix):
            judged += 1
            valid += int(is_valid(prefix, completion))
    return {
        "accuracy": correct / n if n else 0.0,
        "edit_distance": dist / n if n else 0.0,
        "syntax_valid": valid / judged if judged else float("nan"),
        "samples": n,
        "syntax_checked": judged,  # non-empty predictions that could be judged
    }


MODEL_CLASSES = {"letter": LetterModel, "word": WordModel, "ast": AstModel}


def run(model_names: list[str], ns: list[int], ast_ns: list[int], samples: int,
        seed: int = 329, check_syntax: bool = True) -> list[dict]:
    ds = load_dataset(seed=seed)
    print(ds.summary())
    pairs = {unit: sample_positions(ds.test_sources, samples, seed=seed, unit=unit)
             for unit in ("char", "token")}
    rows = []
    for name in model_names:
        for n in (ast_ns if name == "ast" else ns):
            model = MODEL_CLASSES[name](n=n).fit(ds.train_sources)
            res = evaluate_model(model, pairs["char" if name == "letter" else "token"], check_syntax)
            rows.append({"model": name, "n": n, **res})
            print(f"{name:>6} n={n:>2}: acc={res['accuracy']:.3f}  edit={res['edit_distance']:.2f}"
                  f"  syntax_valid={res['syntax_valid']:.3f}  ({res['samples']} samples)", flush=True)
    return rows


METRICS = ("accuracy", "edit_distance", "syntax_valid")


def best_settings(rows: list[dict]) -> list[dict]:
    """For each model, the row with the highest accuracy (ties: lower edit distance)."""
    best: dict[str, dict] = {}
    for row in rows:
        cur = best.get(row["model"])
        key = (row["accuracy"], -row["edit_distance"])
        if cur is None or key > (cur["accuracy"], -cur["edit_distance"]):
            best[row["model"]] = row
    return list(best.values())


def save(rows: list[dict], out_dir: Path = RESULTS_DIR) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "results.csv", index=False)
    best = pd.DataFrame(best_settings(rows))
    best.to_csv(out_dir / "best_settings.csv", index=False)
    print("\nBest n per model (highest accuracy, ties broken by edit distance):")
    print(best.to_string(index=False))

    for metric in METRICS:
        fig, ax = plt.subplots(figsize=(6, 4))
        for name, grp in df.groupby("model"):
            ax.plot(grp["n"], grp[metric], marker="o", label=name)
        ax.set_xlabel("n")
        ax.set_xticks(sorted(df["n"].unique()))
        ax.set_ylabel(metric.replace("_", " "))
        ax.set_title(f"{metric.replace('_', ' ').title()} by n")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"{metric}.png", dpi=150)
        plt.close(fig)
    print(f"Saved results to {out_dir}")


def positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {n}")
    return n


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["letter", "word", "ast"], choices=MODEL_CLASSES)
    parser.add_argument("--n", nargs="+", type=positive_int, default=list(range(1, 11)),
                        help="n values for the letter and word models (default 1 to 10)")
    parser.add_argument("--ast-n", nargs="+", type=positive_int, default=[3, 4, 5],
                        help="n values for the AST model (default 3 4 5)")
    parser.add_argument("--samples", type=positive_int, default=500)
    parser.add_argument("--no-syntax", action="store_true", help="skip the syntax compliance check (faster)")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR,
                        help="output folder (default: results/, which the editor reads best_settings.csv from; "
                             "use another folder for partial runs)")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    save(run(args.models, args.n, args.ast_n, args.samples, check_syntax=not args.no_syntax), args.out)


if __name__ == "__main__":
    main()
