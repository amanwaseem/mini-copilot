# Mini Co-Pilot for Coding

[![tests](https://github.com/amanwaseem/mini-copilot/actions/workflows/tests.yml/badge.svg)](https://github.com/amanwaseem/mini-copilot/actions/workflows/tests.yml)

A small code completion tool for Python built from n-gram language models. It learns from real open-source projects and suggests how to finish the code you are typing, live, inside a simple text editor.

COSC 329 (Learning Analytics) term project, UBC Okanagan, Winter 2026 Term 1.
Project Option 1 (Mini-Copilot), 1-person option.
Author: Aman Ullah Waseem

- **Repository:** https://github.com/amanwaseem/mini-copilot
- **Final report:** [docs/report.md](docs/report.md) (setup, results, discussion, editor experience)
- **Project plan:** [docs/plan.md](docs/plan.md) · **Coding experience:** [docs/coding_experience.md](docs/coding_experience.md)

## Contents

[What it does](#what-it-does) · [Project status](#project-status) · [Repository layout](#repository-layout) · [Setup](#setup) · [Usage](#usage) · [Testing](#testing) · [Method](#method) · [Results](#results) · [Known issues and limitations](#known-issues-and-limitations) · [Libraries](#libraries)

## What it does

Three models predict what comes next at the cursor:

| Model | Unit | What it predicts |
|---|---|---|
| Letter n-gram | characters | the rest of the word being typed (`imp` → `ort`) |
| Word n-gram | tokens (names, keywords, operators) | the next few tokens on the line (`for i in` → `range ( len (`) |
| AST n-gram | tokens labelled with their syntax node | like the word model, but conditioned on the enclosing syntax node from the abstract syntax tree (function def, import, argument list) and filtered so suggestions stay syntax compliant |

All models use Laplace smoothing so tokens never seen in training still get a non-zero probability, and back off to shorter contexts when a context was never seen. The letter and word models are evaluated for every **n from 1 to 10**, and the AST model alongside them, on held-out projects with two metrics: **accuracy** and **edit distance** between the suggested completion and the code that was actually written. Syntax compliance of each suggestion is reported as a third check.

## Project status

**Complete.** Every feature in the original [project plan](docs/plan.md) is implemented, tested and demonstrated. All 139 unit tests pass locally; GitHub Actions runs them on every push (130 pass there and the 9 that need a display window are skipped). There are no open bugs; the one bug found during the project is fixed (see [Known issues and limitations](#known-issues-and-limitations)).

| # | Feature from the plan | Status | Code | Tests | Demonstrated in |
|---|---|---|---|---|---|
| 1 | 10+ projects in one language, sources documented | Done (14 Python projects) | `copilot/data/collect.py`, `data/repos.txt`, `data/sources.csv` | — (downloads from GitHub) | [Method](#method), `data/sources.csv` |
| 2 | 70% training / 30% testing split | Done (69% / 31% by lines, split by project) | `copilot/data/dataset.py` | `test_dataset.py`, `test_models.py` | [Method](#method) |
| 3 | Smoothing for unseen words | Done (Laplace + backoff) | `copilot/models/ngram.py` | `test_models.py` | [Method](#method) |
| 4 | Letter n-gram model, n = 1 to 10 | Done | `copilot/models/letter_model.py` | `test_models.py`, `test_evaluate.py` | [Results](#results) |
| 5 | Word n-gram model, n = 1 to 10 | Done | `copilot/models/word_model.py`, `copilot/tokenizer.py` | `test_models.py`, `test_evaluate.py` | [Results](#results) |
| 6 | AST model of the language | Done (parso scopes, n = 1 to 10) | `copilot/models/ast_model.py` | `test_models.py`, `test_evaluate.py` | [Results](#results) |
| 7 | Truncate test files, error-tolerant parser, fill in missing syntax, check syntax compliance | Done | `copilot/evaluate.py`, `copilot/syntax.py` | `test_syntax.py`, `test_evaluate.py` | [Results](#results) (syntax column) |
| 8 | Accuracy and edit distance metrics | Done | `copilot/evaluate.py` | `test_models.py`, `test_syntax.py` | [Results](#results), `results/` |
| 9 | Results for every n and the AST model; pick the best model | Done (word, n = 8) | `copilot/evaluate.py` → `results/` | `test_evaluate.py` | [Results](#results), [Best model](#best-model) |
| 10 | Best model in a text editor | Done | `copilot/editor.py` | `test_editor_gui.py` | [Usage](#usage), [coding experience](docs/coding_experience.md) |
| 11 | Swap in a second model and compare | Done (AST, n = 4) | `copilot/editor.py`, `copilot/editor_log.py`, `copilot/editor_replay.py` | `test_editor_log.py`, `test_editor_replay.py`, `test_editor_gui.py` | [coding experience](docs/coding_experience.md) |
| 12 | Report on setup, results and editor experience | Done | — | — | [docs/report.md](docs/report.md) |

## Repository layout

```
copilot/
  tokenizer.py        word-level (tokenize) and letter-level tokenization
  syntax.py           fills in missing syntax after the cursor and checks syntax compliance
  models/
    ngram.py          generic n-gram model: counts, Laplace smoothing, backoff
    letter_model.py   character model
    word_model.py     token model
    ast_model.py      syntax-aware model (parso + ast validity check)
  data/
    collect.py        download the dataset projects from GitHub
    dataset.py        load .py files, 70/30 train/test split by project
  evaluate.py         accuracy, edit distance and syntax compliance for each model and n, plus charts
  editor.py           tkinter editor with live suggestions and a Model menu
  editor_log.py       log and summarize suggestions shown / accepted / dismissed
  editor_replay.py    scripted coding session: types the same tasks into the editor with each model
data/repos.txt        the open-source projects used as the dataset
data/sources.csv      exact commit, file count and line count of every project
docs/
  report.md           final report
  plan.md             project plan, requirements and timeline
  coding_experience.md  coding session with the word and AST models in the editor
  img/                editor screenshots used in the report
results/
  results.csv         every model and n: accuracy, edit distance, syntax validity
  best_settings.csv   best n per model (read by the editor)
  *.png               one chart per metric
  editor_session.json every suggestion from the scripted coding session
tests/                unit tests (see Testing)
.github/workflows/    runs the tests on every push and pull request
```

The table in [Project status](#project-status) maps each feature of the plan to these files.

## Setup

Requires Python 3.10+ (tkinter ships with the standard Python installers).

```bash
git clone https://github.com/amanwaseem/mini-copilot.git
cd mini-copilot
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

**1. Build the dataset** (shallow-clones the projects in `data/repos.txt` into `data/raw/` and records them in `data/sources.csv`):

```bash
python -m copilot.data.collect
python -m copilot.data.collect --search 10   # optionally add more repos via the GitHub REST API
```

Set a `GITHUB_TOKEN` environment variable to avoid API rate limits when using `--search`.

**2. Evaluate the models:**

```bash
python -m copilot.evaluate                                   # letter + word for n = 1..10, AST for n = 3, 4, 5
python -m copilot.evaluate --ast-n 1 2 3 4 5 6 7 8 9 10      # AST for n = 1..10 too (as in Results)
python -m copilot.evaluate --models word --n 1 2 3 --samples 200 --out results/quick   # a quicker subset
```

Results are written to `results/results.csv`, `results/best_settings.csv` (best n per model) and one chart per metric: `results/accuracy.png`, `results/edit_distance.png` and `results/syntax_valid.png`. The full run takes about 10 minutes, mostly for the AST model. The editor reads its default n per model from `results/best_settings.csv`, so write partial runs to another folder with `--out`.

**3. Try the editor:**

```bash
python -m copilot.editor                       # the best model from the evaluation, at its best n
python -m copilot.editor --model ast --n 4     # a specific model and n
```

Type Python code and a grey suggestion appears after a short pause. Press **Tab** to accept it or **Esc** to dismiss it.

**Swap in a second model** with the **Model** menu: each model is trained the first time it is selected, at its best n from `results/best_settings.csv`, and is then kept in memory. To compare two models in one session, train the second one at startup and log what happens to every suggestion:

```bash
python -m copilot.editor --compare ast --log results/editor_log.csv
python -m copilot.editor_log results/editor_log.csv   # shown / accepted / dismissed per model
```

The coding session in [docs/coding_experience.md](docs/coding_experience.md) is scripted, so it can be repeated exactly: `python -m copilot.editor_replay --screenshots docs/img` types the same three tasks into the editor with the word and AST models and logs every suggestion.

## Testing

The project is tested at three levels, each with its own pass criterion.

| Level | What is checked | Pass criterion | Data | How to run |
|---|---|---|---|---|
| **Unit tests** (139) | every module: tokenizer, n-gram counting, smoothing and backoff, the three models, the 70/30 split, syntax fill-in and compliance check, sampling of cursor positions, metrics, best-n selection, editor key handling, model switching and logging | all tests pass (`pytest` exit code 0) locally, and on [GitHub Actions](https://github.com/amanwaseem/mini-copilot/actions/workflows/tests.yml) for every push and PR | small in-memory corpora in [`tests/conftest.py`](tests/conftest.py) and inside each test, plus `tmp_path` files; no download needed | `python -m pytest -v` |
| **Model evaluation** | how well each model (letter, word, AST; n = 1 to 10) predicts code from projects it never saw | reported, not pass/fail: **accuracy** (first predicted token or character correct), **edit distance** (Levenshtein, lower is better) and **syntax validity** (share of suggestions after which the file can still be finished as valid Python) | the 6 held-out test projects in [`data/sources.csv`](data/sources.csv) (exact commits), 500 cursor positions per model; downloaded with `python -m copilot.data.collect` | `python -m copilot.evaluate --ast-n 1 2 3 4 5 6 7 8 9 10` → [`results/results.csv`](results/results.csv) |
| **Editor session** | the best and second model inside the real editor | reported: suggestions shown / accepted / dismissed, first token right, suggestions that break syntax, time per key | the scripted coding tasks in [`copilot/editor_replay.py`](copilot/editor_replay.py); every suggestion in [`results/editor_session.json`](results/editor_session.json) | `python -m copilot.editor_replay` |

The evaluation and the editor session are deterministic (fixed seeds and a fixed script), so rerunning them reproduces the numbers in [Results](#results) and in [docs/coding_experience.md](docs/coding_experience.md).

Unit tests by file:

| File | Test cases | Covers |
|---|---:|---|
| [`test_models.py`](tests/test_models.py) | 14 | tokenizer on complete and incomplete code; n-gram counts, Laplace probabilities and backoff; letter and word completions; edit distance; AST model filter never breaks a completable prefix; split is about 70/30; all models work for n = 1 to 10 |
| [`test_syntax.py`](tests/test_syntax.py) | 23 | filling in missing syntax after the cursor; rejecting broken code; cuts inside strings are not judged; syntax validity counting |
| [`test_evaluate.py`](tests/test_evaluate.py) | 16 | n = 1 to 10 by default; best n per model (ties broken by edit distance); CSVs and three charts written; AST at n = 1 is a unigram per scope; cursor positions skip strings and comments |
| [`test_dataset.py`](tests/test_dataset.py) | 37 | split is deterministic, by project, never empty; virtual environments and projects without code are skipped |
| [`test_editor_log.py`](tests/test_editor_log.py) | 22 | suggestion log format; acceptance rate per model; reading best n; model specs; each model trained only once |
| [`test_editor_replay.py`](tests/test_editor_replay.py) | 20 | first-token and mid-word classification; session statistics; the coding script is valid Python; the replay types the whole script and logs every suggestion |
| [`test_editor_gui.py`](tests/test_editor_gui.py) | 7 | Tab accepts, typing dismisses, modifier keys keep the suggestion; switching models from the menu; suggestions still visible at exit are logged |

Many tests are parametrized over several inputs, so the 71 test functions run as 139 test cases. The 9 tests that open a real tkinter window (all of `test_editor_gui.py` and two replay tests) are skipped automatically where no display is available, as on GitHub Actions; run them locally to cover the editor.

## Method

- **Dataset:** 14 open-source Python projects from GitHub, listed with their exact commits in `data/sources.csv`. The code is split **70% training / 30% testing** (measured in lines of code), and the split is **by project**, so the models are tested on code from projects they never saw.
- **Training:** there is no gradient training. Training a model means one pass over the 503 training files that counts how often each symbol follows each context of length 0 to n−1 (`NgramModel.fit`). The AST model keeps one such table per syntax scope plus a scope-free fallback. Training takes from a few seconds (word, AST) to about 20 seconds (letter, n = 10) on a laptop, and happens automatically when the evaluation or the editor starts.
- **Smoothing:** the dataset is small, so many contexts and tokens in the test set never appear in training. Laplace (add-one) smoothing gives every unseen token a small non-zero probability, and the models back off to shorter contexts when the full context is unseen.
- **Tokenization:** the standard `tokenize` module splits code into names, keywords and operators. String and number literals are collapsed to `<STR>` and `<NUM>` to keep the vocabulary small; newlines and indentation become special tokens.
- **Prediction experiment:** each sample takes a **full test file and truncates it** at a random cursor position, which becomes the word prediction context; the code that actually followed is the target. Cursor positions are only placed in code, never inside a string, docstring or comment, where the model would be predicting prose (and an open string or comment would make any prediction look syntax compliant).
- **AST on incomplete code:** Python's `ast` parser fails on code with syntax errors, and truncated code almost always has some. The AST model therefore uses `parso`, an **error-tolerant parser**, to get the syntax tree (and the node type around the cursor) from incomplete code.
- **Syntax compliance:** to check a prediction, the **missing syntax tokens after the cursor are filled in** (closing brackets, a placeholder expression, a `:` and block body) and the result is parsed with `ast` (`copilot/syntax.py`). A prediction is compliant if the code can still be finished as valid Python. The AST model uses this check to skip candidates that would break the code; the evaluation reports it for every model.
- **Metrics:** *accuracy* is the share of samples where the first predicted token (or character, for the letter model) is correct. *Edit distance* is the Levenshtein distance between the suggested completion and the code that actually followed, which gives partial credit to suggestions that are close but not exact.

## Results

Evaluated on the 6 held-out test projects (attrs, httpx, prettytable, pluggy, requests, sampleproject; 209 files, 31% of the lines) after training on the other 8, with 500 sampled cursor positions per model and every n from 1 to 10 for all three models:

```bash
python -m copilot.evaluate --ast-n 1 2 3 4 5 6 7 8 9 10
```

Positions where there was nothing to predict are skipped, so the letter model is scored on 341 positions and the word and AST models on 497. Full numbers are in [`results/results.csv`](results/results.csv), and the best n per model is in [`results/best_settings.csv`](results/best_settings.csv).

| n | Letter acc. | Letter edit | Letter syntax | Word acc. | Word edit | Word syntax | AST acc. | AST edit | AST syntax |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.000 | 4.75 | n/a | 0.000 | 9.71 | n/a | 0.171 | 10.49 | 1.000* |
| 2 | 0.194 | 13.14 | **0.978** | 0.256 | 11.89 | 0.430 | 0.209 | 12.90 | 1.000* |
| 3 | 0.437 | 4.60 | 0.948 | 0.332 | 10.85 | 0.789 | 0.272 | 12.53 | 1.000* |
| 4 | 0.604 | 4.04 | 0.900 | 0.342 | 10.70 | 0.779 | **0.282** | 12.32 | 1.000* |
| 5 | 0.622 | 4.05 | 0.931 | 0.346 | 10.72 | 0.786 | 0.256 | **12.12** | 1.000* |
| 6 | 0.628 | 3.87 | 0.928 | 0.352 | 10.77 | 0.779 | 0.260 | 12.15 | 1.000* |
| 7 | 0.616 | 3.91 | 0.942 | 0.356 | **10.65** | **0.799** | 0.260 | 12.16 | 1.000* |
| 8 | 0.622 | **3.86** | 0.932 | **0.366** | 10.70 | **0.799** | 0.264 | 12.13 | 1.000* |
| 9 | 0.628 | 3.96 | 0.928 | 0.364 | 10.66 | 0.793 | 0.264 | 12.14 | 1.000* |
| 10 | **0.633** | 3.92 | 0.932 | 0.364 | 10.66 | 0.796 | 0.262 | 12.17 | 1.000* |

Accuracy and syntax validity are higher-is-better; edit distance (in characters) is lower-is-better.
- **Letter model:** accuracy means the first predicted character is right, and edit distance is measured against the rest of the current word.
- **Word and AST models:** accuracy means the first predicted token is right, and edit distance is measured over the next 6 tokens.

The letter numbers are therefore not directly comparable with the other two. Syntax validity is the share of non-empty predictions after which the truncated file can still be finished as valid Python (see [Method](#method)). It is n/a where a model makes no non-empty prediction. \*The AST model's 100% is guaranteed by its filter, which runs the same check, so it is not an experimental result (see below).

![Accuracy by n](results/accuracy.png)

![Edit distance by n](results/edit_distance.png)

![Syntax validity by n](results/syntax_valid.png)

### Interpretation

**n = 1: syntax beats no context.** With no context, the letter and word models always predict their most frequent symbol:
- the **letter** model predicts a space, which ends the word
- the **word** model predicts the newline token, which ends the line

So both suggest nothing and score 0. The **AST** model at n = 1 is a separate unigram for each syntax scope: inside an import it predicts the most common token in imports, inside an argument list the most common token in argument lists, and so on. That alone gets 17% of the next tokens right. The syntax tree carries real information, even with no token context at all.

**Longer context helps until the training data runs out.**
- **Letter model:** its accuracy rises steeply from 0.19 (n = 2) to 0.60 (n = 4), then flattens around 0.62–0.63. Character contexts are short and very repetitive, so even 10-character contexts are often seen in training.
- **Word model:** it improves quickly up to n = 3 (0.332), then slowly to 0.366 at n = 8. Its edit distance stays between 10.65 and 10.85 from n = 3 on.
- **AST model:** it peaks at n = 4 (0.282), then drops to about 0.26 and barely changes from n = 5 on. Labelling every token with its syntax scope splits the counts across many more contexts. Long contexts are therefore rarely seen, the model backs off to shorter ones, and adding more n changes little.

**Most differences past n ≈ 5 are noise.** With 497 positions, the standard error of an accuracy near 0.35 is about ±0.02. Every word-model setting from n = 5 to 10 is within that range of the best one.

**The word model often breaks the syntax.**
- It breaks the syntax in about 1 in 5 suggestions for n ≥ 3, and in more than half of its suggestions at n = 2, where it has only one token of context.
- The letter model mostly finishes identifiers, which rarely breaks anything, so it scores about 93%.

**The AST model's 100% comes from its filter.** It tries each candidate token with the same check used for scoring, and stops when every candidate would break the syntax. So its 100% isn't an independent measurement; it shows the filter works. That has two costs:
- **Fewer suggestions.** The model stops more often: at n = 4 it gives a judged suggestion at 331 positions against 357 for the word model, so it stays silent about 5% more often.
- **Lower accuracy.** Its scope tables are sparser, so it is about 5 to 10 points less accurate than the word model at every n ≥ 2.

This metric also found a bug. Before the fix in [#9](https://github.com/amanwaseem/mini-copilot/issues/9), the AST model scored only 63–68% validity, below the unfiltered word model. The cause was its filter falling back to an invalid token when no candidate was valid.

### Best model

**The word model with n = 8** (highest accuracy: 0.366, edit distance 10.70) is the best model and the default in the editor.

- Among the two models that predict the next tokens, the word model beats the AST model on accuracy and edit distance at every n ≥ 2.
- The letter model has the highest raw accuracy (0.63 at n = 10), but it solves an easier task: finishing the current word, not predicting what comes next. So it isn't the best *code completion* model.
- `best_settings` picks the n with the highest accuracy, which is n = 8 for the word model. n = 5 to 10 are within noise of it.

**The AST model (n = 4)** is the second model in the editor. It answers the obvious question about the best model: is it worth giving up about 8 points of accuracy so that no suggestion ever breaks the syntax? In a coding session with both ([docs/coding_experience.md](docs/coding_experience.md)) the answer was no: the word model's first token was right 29% of the time against 18%, and its broken suggestions cost nothing because a suggestion is only inserted when Tab is pressed.

### How the results could be improved

The full discussion is in the [report](docs/report.md#7-discussion). In short:
- **Better smoothing.** Laplace smoothing never changes *which* token is suggested, because adding one to every count keeps the ranking the same. Interpolated **Kneser-Ney** smoothing, which mixes the evidence from all context lengths, should help most for long n, where the model now trusts a context seen only once.
- **More data.** Accuracy stops improving past n ≈ 5 because long contexts are rarely seen in only 145k training lines. More projects would push that point further out, especially for the AST model, whose counts are split across 17 scopes.
- **Use the current file.** Most wrong suggestions are names from the training projects. A cache model that also counts the tokens of the file being edited would suggest the user's own names.
- **Smarter decoding.** Suggestions are built greedily, one most-likely token at a time. Beam search, or stopping when the model is unsure, would give shorter suggestions that are more often fully right.
- **Neural models.** A small transformer or LSTM over the same tokens would capture longer context without the sparsity problem, at a much higher training cost.

## Known issues and limitations

**Bugs:** no open bugs. Fixed during the project:
- [#9](https://github.com/amanwaseem/mini-copilot/issues/9): the AST model emitted syntax-breaking tokens when no candidate passed its filter (validity 63–68%). Fixed: it now stops instead (validity 100%), with a regression test (`test_ast_stops_when_every_candidate_is_invalid`).

**Limitations** (from the evaluation and [coding experience](docs/coding_experience.md)):
- **Suggestions mid-word.** The word and AST models also suggest while the cursor is halfway through a name and predict as if the name were finished. These suggestions (30–38% of all shown) were never right.
- **Placeholder literals.** Strings and numbers are collapsed to `<STR>` and `<NUM>` in training, so suggestions show `""` and `0` instead of real values.
- **Memorized training code.** With long contexts the models sometimes repeat whole lines from the training projects (test names, project-specific variables), because many training files are test suites.
- **Indentation.** A suggestion that starts a new line does not always keep the indentation of the current block.
- **Long suggestions.** Up to 6 tokens are suggested, but one wrong token makes the whole suggestion unusable, so few are accepted as a whole (4% for the word model).
- **Editor screenshots** in `copilot.editor_replay --screenshots` work only on macOS (they use `screencapture`); the replay itself works everywhere tkinter does.

## Libraries

`tokenize`, `ast`, `collections` (standard library); `parso`; `nltk` (edit distance); `pandas` and `matplotlib` (results); `tkinter` (editor); `requests` (GitHub REST API).
