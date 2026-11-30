# Coding experience with the best model and a second model

Week 12 deliverable: integrate the best model into a text editor, swap in a second model, and document what coding with each one is like.

The offline metrics (README, Results) say which model predicts held-out code best. This document checks whether that holds up when code is actually typed in the editor with the suggestions on.

## Setup

| | Best model | Second model |
|---|---|---|
| Model | **word** (token n-gram) | **ast** (syntax-aware token n-gram) |
| n | 8 | 4 |
| Why this one | highest accuracy in the evaluation | its filter guarantees 100% syntax compliance; tests whether that is worth about 8 points of accuracy |

Both models are trained on the 8 training projects (145,478 lines, see the README, Method section).

### How the session was run

The session is scripted, so it is identical for both models and can be repeated exactly:

```bash
python -m copilot.editor_replay --screenshots docs/img   # types the script with each model (add --force to rerun)
python -m copilot.editor_log results/editor_session_log.csv
```

[`copilot/editor_replay.py`](../copilot/editor_replay.py) drives the real editor window (the same `Editor` class, Model menu switch, and suggestion log as a manual session). It types the coding script below one key at a time. After every key the editor's own `suggest()` runs, which is what happens in normal use when the typist pauses for 150 ms. The typist presses **Tab** only when the grey suggestion is exactly what they were about to type, and otherwise keeps typing, which dismisses it.

This is a "pause after every key" typist, so it sees more suggestions than a person who types fluently and only pauses now and then. It is also strict: a suggestion that is right for two tokens and then goes wrong is not accepted, because accepting it would mean deleting the wrong part. To credit suggestions that start well, the session also counts how often the **first token** of a suggestion is right, for suggestions made between tokens. The token has to match exactly, on the same line and with the same indentation: a `0` is not a `1`, and a `def` at column 0 is not the indented `def` of the next method. Every suggestion and its outcome is saved in `results/editor_session.json`, one line per suggestion.

A manual session works the same way: `python -m copilot.editor --model word --compare ast --log results/editor_log.csv`, then **Model → ast** to switch.

## Coding script

The same three tasks with each model, typed into one file in this order (569 characters in all).

1. **Load JSON:** a function that opens a file and returns the parsed config.
   ```python
   import json


   def load_config(path):
       with open(path) as f:
           return json.load(f)
   ```
2. **Small class:** a counter with a constructor and two methods.
   ```python
   class Counter:
       def __init__(self):
           self.counts = {}

       def add(self, item):
           self.counts[item] = self.counts.get(item, 0) + 1

       def most_common(self, k):
           return sorted(self.counts.items(), key=lambda kv: kv[1], reverse=True)[:k]
   ```
3. **Loops:** index loops, `enumerate` and a list comprehension.
   ```python
   def summarize(items):
       for i in range(len(items)):
           print(i, items[i])
       for i, item in enumerate(items):
           if item is None:
               return i
       return [str(item) for item in items if item]
   ```

## Results

### Suggestion statistics

From the suggestion log (`python -m copilot.editor_log results/editor_session_log.csv`):

| Model | n | Shown | Accepted | Dismissed | Acceptance rate |
|---|---:|---:|---:|---:|---:|
| word | 8 | 318 | 13 | 305 | 4% |
| ast | 4 | 355 | 2 | 353 | 1% |

From the session details (`results/editor_session.json`):

| Model | n | Shown | Mid-word | First token right (between tokens) | Exactly right | Breaks syntax | Keys typed | Time per key |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| word | 8 | 318 | 121 (38%) | 57 / 197 (29%) | 13 (4%) | 80 (25%) | 556 of 569 | 0 ms (max 2 ms) |
| ast | 4 | 355 | 105 (30%) | 46 / 250 (18%) | 2 (1%) | 0 (0%) | 563 of 569 | 4 ms (max 31 ms) |

- **Mid-word:** suggestions shown while the cursor is halfway through a name or number (`def lo|ad_config`).
- **First token right:** of the suggestions shown between tokens, how many begin with exactly the token typed next.
- **Breaks syntax:** the suggestion makes the code impossible to finish as valid Python (same check as the evaluation, `copilot/syntax.py`).
- **Keys typed:** keys pressed to produce the 569 characters; the rest came from accepted suggestions.
- **Time per key:** time the editor spends on `suggest()` after each key, including keys where nothing is suggested.

### Best model: word (n = 8)

- **Helpful suggestions.** The model knows common Python idioms and gets the first token right about 3 times in 10 between tokens:
  - after `for i` it suggests ` in range(total):`, after `for i, item in` → ` enumerate(node.items)`
  - after `class Counter:` / `def` → ` __init__(self, iterable)`, after `def add` → `(self, key: t`
  - after `return sorted(self.counts.items` → `():`, after `reverse=` → ` True)`
  - after `[str(item) for` → ` item in value]`

  The 13 suggestions it got exactly right were all single closing tokens: `)`, `:` and `]` at the end of a call, a block header or a subscript. Those saved 13 keystrokes out of 569 (2%).
- **Wrong or distracting suggestions.** Most suggestions start right and then continue with names from the training projects (`range(total)`, `enumerate(node.items)`, `with open(os.path.join`, `def add(self, key: t.Any`, screenshot below), so the whole suggestion can't be accepted. Some are memorized lines: after `self.counts = {}` and a new line it suggests `def test_chunk_split_on_line_break_before_epilogue(self):` at column 0, a test name from one of the training projects. 38% of suggestions appear halfway through a name, where the model treats the partial name as finished and predicts what follows it (`def l` → ` =[0, 0,`, `re` of `return` → `.compile("")`); none of them was ever right.
- **Suggestions that broke the syntax.** 80 of 318 (25%), close to the 20% the evaluation measured. Typical cases: `except OSError as e:` suggested after a `return` with no `try`, `self.counts` → `[to_discard] == 0:` in an assignment, and placeholder literals (`"", ""),(`) that close brackets that were never opened.
- **Speed.** Under 3 ms per key, so suggestions appear as soon as typing pauses.
- **Overall.** Useful as a hint for the next token, especially keywords, `self` and closing punctuation; rarely useful as a whole suggestion.

![Word model suggesting (self, key: t after def add](img/word_model.png)

### Second model: ast (n = 4)

- **Helpful suggestions.** Fewer than the word model: the first token is right 18% of the time between tokens (46 of 250). It gets the structure right in places: after `for` it suggests ` i in range(0)`, after `for i, item in enumerate(items)` it suggests `:` (followed by ` ...`), after `self.counts` it suggests ` =`, and after `if item is` it suggests ` None`, which was accepted as is.
- **Wrong or distracting suggestions.** With only 3 tokens of context it falls back on what is common in that kind of scope rather than what fits this line. In function and method bodies it suggests test-suite code (`self.assertEqual() == ""`, `json.raises(ValidationError).`), and after `self.counts` it suggests `= Counter(chain.from_iterable` (screenshot below). Suggestions are often padded with placeholder literals (`range(0) == ""`) because the filter accepts any continuation that can still be finished, not only ones that look sensible. Its mid-word suggestions (30%) were never right either.
- **Suggestions that broke the syntax.** None (0 of 355), as guaranteed by its filter and as measured in the evaluation.
- **Speed.** About 4 ms per key on average and 31 ms at worst, because each candidate token is checked with the parser. Still well under the 150 ms pause, so not noticeable.
- **Overall.** Never breaks the code, but says what was about to be typed less often, and its suggestions read less like real code, so it was the less helpful of the two.

![AST model suggesting = Counter(chain.from_iterable after self.counts](img/ast_model.png)

## Comparison and conclusion

- **Which model was better to code with?** The **word model**. Its first token was right more often (29% vs 18%), it saved twice as many keystrokes, and its suggestions read more like real code. Its broken suggestions cost nothing in practice: a suggestion is only inserted when Tab is pressed, and a wrong one is dismissed by typing on.
- **Does that match the offline metrics?** Yes. The evaluation ranked the word model first on accuracy (0.366 vs 0.282) and edit distance, and measured that about 1 in 5 of its suggestions breaks the syntax while the AST model's never do; the session shows the same order and the same syntax numbers. Both first-token rates are lower than the evaluation's accuracy (29% vs 36.6% for the word model, 18% vs 28.2% for the AST model), because a new, short file gives the models little context and the script is not from the projects they were trained on. What the metrics miss is *how long* a suggestion should be: accuracy only scores the first predicted token, but the editor shows several tokens, and one wrong token anywhere makes the whole suggestion useless. That is why acceptance is much lower (4% and 1%) than accuracy.
- **What would make the suggestions more useful?**
  - Suggest only at the start of a token, or complete the current name (as the letter model does) instead of predicting past it: this removes the 30–38% of suggestions that come mid-word, none of which was ever right.
  - Shorter suggestions, or accepting one token at a time, so a suggestion that starts right is still usable.
  - Stop a suggestion at the end of the line and keep the indentation of the current block (the word model suggested a `def` at column 0 inside a class).
  - Show real names from the current file instead of `""` and `0` placeholders for string and number literals.
  - More and more varied training data: both models repeat test-suite code because a large share of the training projects is tests.
