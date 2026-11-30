# Coding experience with the best model and a second model

Week 12 deliverable: integrate the best model into a text editor, swap in a second model, and document what coding with each one is like.

The offline metrics (README, Results) say which model predicts held-out code best. This document checks whether that holds up when a person actually types code with the suggestions on.

## Setup

| | Best model | Second model |
|---|---|---|
| Model | **word** (token n-gram) | **ast** (syntax-aware token n-gram) |
| n | 8 | 4 |
| Why this one | highest accuracy in the evaluation | its filter guarantees 100% syntax compliance; tests whether that is worth about 7 points of accuracy |

Both models are trained on the 8 training projects (144,975 lines, see the README, Dataset section). Start the session with both models loaded and logging on:

```bash
python -m copilot.editor --model word --compare ast --log results/editor_log.csv
```

The editor opens with the best model. **Model → ast** switches to the second model without retraining. Every suggestion is logged as `shown`, `accepted` (Tab) or `dismissed` (Esc, or typing over it).

## Coding script

Type the same three tasks with each model, so the two sessions are comparable. Type naturally: accept a suggestion with **Tab** only when it is what you were about to type.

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

**Order:**
1. Do tasks 1–3 with the best model.
2. Clear the editor and switch with the Model menu.
3. Do tasks 1–3 again with the second model.
4. Take one or two screenshots of a typical suggestion for each model.

Afterwards, summarize the log:

```bash
python -m copilot.editor_log results/editor_log.csv
```

## Results

### Suggestion statistics

_Paste the table printed by `python -m copilot.editor_log results/editor_log.csv`._

| Model | n | Shown | Accepted | Dismissed | Acceptance rate |
|---|---:|---:|---:|---:|---:|
| | | | | | |

### Best model: word (n = 8)

- **Helpful suggestions** (examples of what was right):
- **Wrong or distracting suggestions** (examples):
- **Suggestions that broke the syntax:**
- **Speed:** did suggestions appear quickly enough?
- **Overall:**

_Screenshot:_ `docs/img/best_model.png`

### Second model: ast (n = 4)

- **Helpful suggestions:**
- **Wrong or distracting suggestions:**
- **Suggestions that broke the syntax:**
- **Speed:**
- **Overall:**

_Screenshot:_ `docs/img/second_model.png`

## Comparison and conclusion

- Which model was better to code with, and why?
- Does that match the offline metrics (accuracy, edit distance, syntax compliance)? If not, what do the metrics miss?
- What would make the suggestions more useful (longer or shorter completions, multi-line suggestions, ranking, more training data)?
