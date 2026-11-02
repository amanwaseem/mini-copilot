# Mini Co-Pilot for Coding

A small code completion tool for Python built from n-gram language models. It learns from real open-source projects and suggests how to finish the code you are typing, live, inside a simple text editor.

COSC 329 (Learning Analytics) term project, UBC Okanagan, Winter 2026 Term 1.
Author: Aman Ullah Waseem

## What it does

Three models predict what comes next at the cursor:

| Model | Unit | What it predicts |
|---|---|---|
| Letter n-gram | characters | the rest of the word being typed (`imp` → `ort`) |
| Word n-gram | tokens (names, keywords, operators) | the next few tokens on the line (`for i in` → `range ( len (`) |
| AST n-gram | tokens labelled with their syntax node | like the word model, but conditioned on the enclosing syntax (function def, import, argument list) and filtered so suggestions don't introduce syntax errors |

All models use Laplace smoothing and back off to shorter contexts when a context was never seen in training. Each is evaluated for n = 2 to 6 on held-out projects with two metrics: **next-token accuracy** and **edit distance** between the suggested completion and the code that was actually written.

## Repository layout

```
copilot/
  tokenizer.py        word-level (tokenize) and letter-level tokenization
  models/
    ngram.py          generic n-gram model: counts, Laplace smoothing, backoff
    letter_model.py   character model
    word_model.py     token model
    ast_model.py      syntax-aware model (parso + ast validity check)
  data/
    collect.py        download the dataset projects from GitHub
    dataset.py        load .py files, train/test split by project
  evaluate.py         accuracy and edit distance for each model and n, plus charts
  editor.py           tkinter editor with live suggestions
data/repos.txt        the open-source projects used as the dataset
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

**1. Build the dataset** (shallow-clones the projects in `data/repos.txt` into `data/raw/`):

```bash
python -m copilot.data.collect
python -m copilot.data.collect --search 10   # optionally add more repos via the GitHub REST API
```

Set a `GITHUB_TOKEN` environment variable to avoid API rate limits when using `--search`.

**2. Evaluate the models:**

```bash
python -m copilot.evaluate --models letter word ast --n 2 3 4 5 6 --samples 500
```

Results are written to `results/results.csv`, `results/accuracy.png` and `results/edit_distance.png`.

**3. Try the editor:**

```bash
python -m copilot.editor --model word --n 4
```

Type Python code and a grey suggestion appears after a short pause. Press **Tab** to accept it or **Esc** to dismiss it.

**Run the tests:**

```bash
python -m pytest
```

## Method

- **Dataset:** 10+ open-source Python projects from GitHub. Files are split into train and test **by project**, so the models are tested on code from projects they never saw.
- **Tokenization:** the standard `tokenize` module splits code into names, keywords and operators. String and number literals are collapsed to `<STR>` and `<NUM>` to keep the vocabulary small; newlines and indentation become special tokens.
- **Syntax:** `parso` parses incomplete code (the built-in `ast` module fails on syntax errors), giving the node type around the cursor. `ast` and parso error counts are used to reject invalid completions.
- **Evaluation:** cursor positions are sampled at random inside lines of the test files. For each position the model's completion is compared to what actually followed.

## Results

_To be filled in after running the evaluation._

## Libraries

`tokenize`, `ast`, `collections` (standard library); `parso`; `nltk` (edit distance); `pandas` and `matplotlib` (results); `tkinter` (editor); `requests` (GitHub REST API).
