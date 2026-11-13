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

Usage:
    python -m copilot.evaluate                          # everything, defaults below
    python -m copilot.evaluate --models word --n 1 2 3 --samples 200
Writes results/results.csv and one chart per metric in results/.
"""

import argparse
import random
from pathlib import Path

from .data.dataset import load_dataset
from .models import AstModel, LetterModel, WordModel
from .models.letter_model import WORD_BREAKS
from .syntax import checkable, is_valid
from .tokenizer import NEWLINE, detokenize, word_tokens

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


def sample_positions(sources: list[str], k: int, seed: int = 0,
                     unit: str = "token") -> list[tuple[str, str]]:
    """(prefix, rest) pairs cut at random cursor positions inside lines.

    unit="token": cut only where a new token starts (word and AST models).
    unit="char":  cut anywhere, including mid-word (letter model).
    """
    rng = random.Random(seed)
    pairs = []
    candidates = [s for s in sources if len(s) > 200]
    while candidates and len(pairs) < k:
        src = rng.choice(candidates)
        lines = src.splitlines(keepends=True)
        li = rng.randrange(len(lines))
        line = lines[li]
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        start = len(line) - len(line.lstrip())
        if unit == "token":
            # skip cuts inside string literals (strings are collapsed to <STR>)
            cols = [c for c in _token_boundaries(line) if c > start
                    and line[:c].count('"') % 2 == 0 and line[:c].count("'") % 2 == 0]
            if not cols:
                continue
            ci = rng.choice(cols)
        else:
            ci = rng.randrange(start, len(line.rstrip()))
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
            completion = detokenize(pred_tokens)
            if completion and not prefix[-1:].isspace():
                completion = " " + completion
        n += 1
        if check_syntax and completion and checkable(prefix):
            judged += 1
            valid += int(is_valid(prefix, completion))
    return {
        "accuracy": correct / n if n else 0.0,
        "edit_distance": dist / n if n else 0.0,
        "syntax_valid": valid / judged if judged else float("nan"),
        "samples": n,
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


def save(rows: list[dict], out_dir: Path = RESULTS_DIR) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    out_dir.mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "results.csv", index=False)
    for metric in ("accuracy", "edit_distance", "syntax_valid"):
        fig, ax = plt.subplots(figsize=(6, 4))
        for name, grp in df.groupby("model"):
            ax.plot(grp["n"], grp[metric], marker="o", label=name)
        ax.set_xlabel("n")
        ax.set_ylabel(metric.replace("_", " "))
        ax.set_title(f"{metric.replace('_', ' ').title()} by n")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"{metric}.png", dpi=150)
        plt.close(fig)
    print(f"Saved results to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["letter", "word", "ast"], choices=MODEL_CLASSES)
    parser.add_argument("--n", nargs="+", type=int, default=list(range(1, 11)),
                        help="n values for the letter and word models (default 1 to 10)")
    parser.add_argument("--ast-n", nargs="+", type=int, default=[3, 4, 5],
                        help="n values for the AST model (default 3 4 5)")
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--no-syntax", action="store_true", help="skip the syntax compliance check (faster)")
    args = parser.parse_args()
    save(run(args.models, args.n, args.ast_n, args.samples, check_syntax=not args.no_syntax))


if __name__ == "__main__":
    main()
