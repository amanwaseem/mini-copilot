# Project Plan

COSC 329 term project, Option 1: Mini-Copilot, 1-person option.
Aman Ullah Waseem

## Requirements (1-person option)

| Requirement | Where it is done |
|---|---|
| 10+ projects in one language, sources documented | 14 Python projects: `data/repos.txt`, commits in `data/sources.csv` |
| Smoothing for unseen words | Laplace smoothing with backoff: `copilot/models/ngram.py` |
| 70% training / 30% testing | split by project, balanced by lines of code: `copilot/data/dataset.py` |
| Letter n-gram, n = 1 to 10 | `copilot/models/letter_model.py`, `python -m copilot.evaluate` |
| Word n-gram, n = 1 to 10 | `copilot/models/word_model.py`, `python -m copilot.evaluate` |
| AST of the language | `copilot/models/ast_model.py` (parso syntax tree) |
| Truncate full files, error-tolerant parser, fill in missing syntax, check syntax compliance | `copilot/evaluate.py` (truncation), parso (error-tolerant parsing), `copilot/syntax.py` (fill in and check) |
| Accuracy and edit distance metrics | `copilot/evaluate.py` |
| Results for each n and for the AST model | `results/results.csv` and charts |
| Best model in a text editor | `copilot/editor.py` |
| Swap in a second model and compare | Model menu in `copilot/editor.py`; `--compare` and `--log`; `docs/coding_experience.md` |
| Report on setup, results and editor experience | `docs/report.md` |

## Timeline

| Week | Dates | Work | Status |
|---|---|---|---|
| 8 | Oct 26 to 30 | Scope and design: Python as the language, choose 10+ GitHub projects, design tokenizer, models and evaluation | Done |
| 9 | Nov 2 to 6 | Repo set up; dataset download script and source record; 70/30 split; letter and word n-gram models with Laplace smoothing | Done |
| 10 | Nov 9 to 13 (reading week) | AST model with parso; truncation experiment; filling in missing syntax and syntax compliance check; evaluation script for n = 1 to 10; unit tests | Done |
| 11 | Nov 16 to 20 | Full evaluation runs (letter, word and AST, n = 1 to 10); tables and charts; interpret results and pick the best model (word n-gram, n = 8) | Done |
| 12 | Nov 23 to 27 | Best model in the editor; swap in a second model (Model menu, AST model); document the coding experience with both (which is better and why, what is missing) | Done (`docs/coding_experience.md`: word model better to code with) |
| 13 | Nov 30 to Dec 4 | Presentation video: editor demo with both models and evaluation results | Done (submitted separately, not part of the repo) |
| 14 | Dec 7 to 11 | Final report (setup, results, editor experience); README and code cleanup; submit | Done (`docs/report.md`; README: project status, testing, known issues) |
