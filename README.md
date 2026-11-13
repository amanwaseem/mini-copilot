# Mini Co-Pilot for Coding

A small code completion tool for Python built from n-gram language models. It learns from real open-source projects and suggests how to finish the code you are typing, live, inside a simple text editor.

COSC 329 (Learning Analytics) term project, UBC Okanagan, Winter 2026 Term 1.
Project Option 1 (Mini-Copilot), 1-person option.
Author: Aman Ullah Waseem

## What it does

Three models predict what comes next at the cursor:

| Model | Unit | What it predicts |
|---|---|---|
| Letter n-gram | characters | the rest of the word being typed (`imp` → `ort`) |
| Word n-gram | tokens (names, keywords, operators) | the next few tokens on the line (`for i in` → `range ( len (`) |
| AST n-gram | tokens labelled with their syntax node | like the word model, but conditioned on the enclosing syntax node from the abstract syntax tree (function def, import, argument list) and filtered so suggestions stay syntax compliant |

All models use Laplace smoothing so tokens never seen in training still get a non-zero probability, and back off to shorter contexts when a context was never seen. The letter and word models are evaluated for every **n from 1 to 10**, and the AST model alongside them, on held-out projects with two metrics: **accuracy** and **edit distance** between the suggested completion and the code that was actually written. Syntax compliance of each suggestion is reported as a third check.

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
  editor.py           tkinter editor with live suggestions
data/repos.txt        the open-source projects used as the dataset
data/sources.csv      exact commit, file count and line count of every project
results/              evaluation tables and charts
tests/                unit tests
```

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
python -m copilot.evaluate --models word --n 1 2 3 --samples 200   # a quicker subset
```

Results are written to `results/results.csv` plus `results/accuracy.png`, `results/edit_distance.png` and `results/syntax_valid.png`.

**3. Try the editor:**

```bash
python -m copilot.editor --model word --n 4     # the best model from the evaluation
python -m copilot.editor --model ast --n 4      # swap in a second model to compare
```

Type Python code and a grey suggestion appears after a short pause. Press **Tab** to accept it or **Esc** to dismiss it. The model and n are chosen on the command line, so the same editor is used to compare the best model with a second one.

**Run the tests:**

```bash
python -m pytest
```

## Method

- **Dataset:** 14 open-source Python projects from GitHub, listed with their exact commits in `data/sources.csv`. The code is split **70% training / 30% testing** (measured in lines of code), and the split is **by project**, so the models are tested on code from projects they never saw.
- **Smoothing:** the dataset is small, so many contexts and tokens in the test set never appear in training. Laplace (add-one) smoothing gives every unseen token a small non-zero probability, and the models back off to shorter contexts when the full context is unseen.
- **Tokenization:** the standard `tokenize` module splits code into names, keywords and operators. String and number literals are collapsed to `<STR>` and `<NUM>` to keep the vocabulary small; newlines and indentation become special tokens.
- **Prediction experiment:** each sample takes a **full test file and truncates it** at a random cursor position, which becomes the word prediction context; the code that actually followed is the target.
- **AST on incomplete code:** Python's `ast` parser fails on code with syntax errors, and truncated code almost always has some. The AST model therefore uses `parso`, an **error-tolerant parser**, to get the syntax tree (and the node type around the cursor) from incomplete code.
- **Syntax compliance:** to check a prediction, the **missing syntax tokens after the cursor are filled in** (closing brackets, a placeholder expression, a `:` and block body) and the result is parsed with `ast` (`copilot/syntax.py`). A prediction is compliant if the code can still be finished as valid Python. The AST model uses this check to skip candidates that would break the code; the evaluation reports it for every model.
- **Metrics:** *accuracy* is the share of samples where the first predicted token (or character, for the letter model) is correct. *Edit distance* is the Levenshtein distance between the suggested completion and the code that actually followed, which gives partial credit to suggestions that are close but not exact.

## Results

_To be filled in after running the evaluation._

## Libraries

`tokenize`, `ast`, `collections` (standard library); `parso`; `nltk` (edit distance); `pandas` and `matplotlib` (results); `tkinter` (editor); `requests` (GitHub REST API).
