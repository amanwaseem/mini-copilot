# Mini Co-Pilot for Coding: Final Report

COSC 329 (Learning Analytics), UBC Okanagan, Winter 2026 Term 1
Project Option 1 (Mini-Copilot), 1-person option
Aman Ullah Waseem

Code: https://github.com/amanwaseem/mini-copilot (instructions to run everything are in the [README](../README.md))

## 1. Introduction

Code completion tools such as GitHub Copilot suggest how to finish the code a programmer is typing. They are built from very large neural language models. This project asks how far a much simpler model gets: **n-gram language models** trained on a small set of open-source Python projects.

Three models are compared:

| Model | Unit | Predicts |
|---|---|---|
| Letter n-gram | characters | the rest of the word being typed (`imp` → `ort`) |
| Word n-gram | Python tokens | the next few tokens (`for i in` → `range ( len (`) |
| AST n-gram | Python tokens + the syntax node around the cursor | like the word model, but separate statistics per syntax scope, with a filter that rejects suggestions that would break the syntax |

The research questions are:
1. How does the context length **n** (1 to 10) affect each model?
2. Does knowing the **syntax tree** (AST model) give better or more correct suggestions than the plain token model?
3. Which model is the best, and is it actually useful when **coding in an editor**?

## 2. Dataset

The dataset is 14 popular open-source Python projects from GitHub, downloaded by `copilot/data/collect.py`. The exact commit of each project is recorded in [`data/sources.csv`](../data/sources.csv), so the dataset can be rebuilt exactly.

| Project | Files | Lines | Set |
|---|---:|---:|---|
| pallets/werkzeug | 142 | 37,660 | train |
| pallets/click | 91 | 30,581 | train |
| pallets/jinja | 60 | 22,935 | train |
| pallets/flask | 83 | 18,475 | train |
| more-itertools/more-itertools | 7 | 16,825 | train |
| marshmallow-code/marshmallow | 38 | 15,746 | train |
| tqdm/tqdm | 68 | 9,096 | train |
| pallets/itsdangerous | 15 | 1,727 | train |
| python-attrs/attrs | 56 | 21,082 | test |
| encode/httpx | 60 | 17,813 | test |
| psf/requests | 37 | 12,069 | test |
| jazzband/prettytable | 15 | 8,017 | test |
| pytest-dev/pluggy | 36 | 7,356 | test |
| pypa/sampleproject | 5 | 82 | test |

**Split.** The split is **by project**: every file of a project is either in training or in testing. This tests whether the models generalize to code they have never seen, rather than to other files of the same project, which share names and style. The projects are shuffled with a fixed seed and then considered one at a time: a project goes into the test set if that brings the test share closer to 30% of the lines of code (`copilot/data/dataset.py`). One generated file over 200 KB (`more-itertools/tests/test_more.py`) is skipped. The result:

| | Projects | Files | Lines | Share |
|---|---:|---:|---:|---:|
| Training | 8 | 503 | 145,478 | 69% |
| Testing | 6 | 209 | 66,419 | 31% |

## 3. Method

### 3.1 Tokenization

- **Word and AST models:** Python's `tokenize` module splits code into names, keywords and operators. String and number literals are replaced by `<STR>` and `<NUM>`, which keeps the vocabulary small (14,322 token types in training); newlines and indentation become special tokens. The tokenizer also works on incomplete code, which is what the editor sees.
- **Letter model:** every character is a symbol (816 distinct characters in training).

### 3.2 n-gram models with smoothing and backoff

All three models share one n-gram class (`copilot/models/ngram.py`). An n-gram model assumes that the next symbol depends only on the previous n − 1 symbols (the Markov assumption).

**Training** is counting: one pass over the training files records how often each symbol follows each context of length 0 to n − 1. No gradient descent or tuning is involved. Training takes a few seconds for the word and AST models and about 20 seconds for the letter model at n = 10, on a laptop.

**Laplace (add-one) smoothing.** Many contexts and tokens in the test projects never occur in training. Laplace smoothing adds one to every count, so

P(w | context) = (count(context, w) + 1) / (count(context) + V)

where V is the vocabulary size plus one for unknown symbols. No token gets probability zero.

**Backoff.** When the full context of n − 1 symbols never occurred in training, the model uses the longest shorter context that did occur, down to no context at all.

**Prediction** is greedy: the most frequent next symbol is appended and the step is repeated, up to 6 tokens (or 20 characters for the letter model). A completion stops at the end of the line or the current word.

### 3.3 AST model

The AST model (`copilot/models/ast_model.py`) labels every token with its **syntax scope**: the nearest enclosing node of the syntax tree out of 17 types, such as module level, class body, function definition, `for` statement, import, argument list, or subscript. It keeps a separate n-gram table per scope, plus a scope-free model as the fallback. At the cursor, it finds the scope and predicts from that scope's table.

Python's built-in `ast` parser fails on code with a syntax error, and code that is being typed almost always has one. The model therefore uses **parso**, an error-tolerant parser that returns a tree with error nodes instead of failing. Error nodes are skipped when looking for the scope, so half-typed code gets the same scope label as the finished code in training.

### 3.4 Syntax compliance check

To check whether a suggestion keeps the code valid, `copilot/syntax.py` **fills in the missing syntax after the cursor**: it closes open brackets, adds a placeholder expression after a trailing operator, and adds a body after a block header ending in `:`. The result is then parsed with `ast`. A suggestion is *syntax compliant* if the code can still be finished as valid Python.

The AST model uses this check as a filter. It tries its candidate tokens in order of frequency and keeps the first that passes. If none passes, it stops the suggestion there. The evaluation uses the same check to score every model.

### 3.5 Editor

`copilot/editor.py` is a tkinter text editor. After a 150 ms pause in typing, the current model suggests a completion in grey after the cursor. **Tab** accepts it and **Esc** or typing dismisses it. The **Model** menu switches between the letter, word and AST models at runtime, each at its best n. Every suggestion and its outcome (shown, accepted, dismissed) can be logged to a CSV file for comparison.

## 4. Experimental setup

**Truncation.** Each test sample takes a **full test file and truncates it** at a random cursor position. The code before the cursor is the context, and the code that actually followed is the target. Cursor positions are only placed in code, never inside a string, docstring or comment, where the model would be predicting English text. 500 positions are sampled with a fixed seed (329). The word and AST models are scored on the same token positions for every n; the letter model uses its own character positions (which may fall mid-word), sampled the same way. Positions with nothing to predict are skipped, which leaves 341 positions for the letter model and 497 for the word and AST models.

**Metrics.**
- **Accuracy:** the share of positions where the first predicted token (or character, for the letter model) is exactly right. Higher is better.
- **Edit distance:** the Levenshtein distance in characters between the suggestion and the code that actually followed (the next 6 tokens, or the rest of the current word for the letter model). It gives partial credit to suggestions that are close. Lower is better.
- **Syntax validity:** the share of non-empty suggestions that are syntax compliant (Section 3.4). Higher is better.

**Settings.** All three models are evaluated for every n from 1 to 10:

```bash
python -m copilot.evaluate --ast-n 1 2 3 4 5 6 7 8 9 10
```

The full run takes about 10 minutes and writes [`results/results.csv`](../results/results.csv), [`results/best_settings.csv`](../results/best_settings.csv) and one chart per metric.

## 5. Results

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

Bold marks the best value per column. *The AST model's 100% is guaranteed by its filter (Section 3.4), so it is not an independent measurement. The letter model's numbers are not directly comparable with the other two, because it solves an easier task: finishing the current word.

![Accuracy by n](../results/accuracy.png)

![Edit distance by n](../results/edit_distance.png)

![Syntax validity by n](../results/syntax_valid.png)

**Best model: the word model with n = 8.** It has the highest accuracy of the two models that predict the next tokens (0.366), and it beats the AST model on accuracy and edit distance at every n ≥ 2. It is the default model in the editor. The AST model at n = 4 is the second model.

## 6. Editor integration and coding experience

The best model (word, n = 8) and the second model (AST, n = 4) were compared in the editor on the same scripted coding session: three short tasks (load a JSON file, a small counter class, and some loops), 569 characters typed one key at a time. The script drives the real editor window, so the session can be repeated exactly (`python -m copilot.editor_replay`). The full write-up, with every suggestion logged, is in [coding_experience.md](coding_experience.md).

| Model | Suggestions shown | Accepted | First token right (between tokens) | Breaks syntax | Time per key |
|---|---:|---:|---:|---:|---:|
| word, n = 8 | 318 | 13 (4%) | 57 / 197 (29%) | 80 (25%) | under 3 ms |
| AST, n = 4 | 355 | 2 (1%) | 46 / 250 (18%) | 0 (0%) | 4 ms (max 31 ms) |

![Word model suggesting (self, key: t after def add](img/word_model.png)

- **Word model.** It knows common idioms: after `for i` it suggests ` in range(total):`, and after `reverse=` it suggests ` True)`. Most suggestions start right but then continue with names from the training projects (`range(total)`, `enumerate(node.items)`), so the whole suggestion cannot be accepted. One in four suggestions would break the syntax, close to the evaluation's one in five.
- **AST model.** It never breaks the syntax, but its suggestions are right less often and read less like real code. With only 3 tokens of context it falls back on what is common in that scope, which is often test-suite code (`self.assertEqual() == ""`).
- **Verdict.** The word model was better to code with. Its broken suggestions cost nothing in practice, because a suggestion is only inserted when Tab is pressed.

## 7. Discussion

### 7.1 Were the results expected?

**Partly expected: longer context helps, then stops helping.** This is the classic behaviour of n-gram models. A longer context makes predictions more specific, but the number of possible contexts grows exponentially with n, and 145k lines of training code cannot cover them. Past a certain n, most test contexts were never seen in training and the model backs off to a shorter one, so adding more n changes little:
- **Letter model:** accuracy rises from 0.19 (n = 2) to 0.60 (n = 4), then flattens around 0.62–0.63. Character contexts are short and very repetitive, so even 10-character contexts are often seen in training.
- **Word model:** it improves quickly up to n = 3 (0.332), then slowly to 0.366 at n = 8.
- **AST model:** it peaks earlier, at n = 4 (0.282), and then drops slightly.

**Differences past n ≈ 5 are mostly noise.** With 497 positions, the standard error of an accuracy near 0.35 is √(0.35 × 0.65 / 497) ≈ 0.02. Every word-model setting from n = 5 to 10 is within that range of the best one. n = 8 is the best measured value, but not clearly better than n = 5.

**Unexpected: the AST model is less accurate than the word model.** It has strictly more information (the syntax scope as well as the tokens), so I expected it to be at least as accurate. It is 5 to 10 points less accurate at every n ≥ 2. The reason is again sparsity. Splitting the training counts across 17 scopes means each scope's table is trained on a fraction of the data, so its long contexts are seen even more rarely. This is also why it peaks at a shorter n than the word model. The filter costs some accuracy too: when the most frequent token would break the syntax, it suggests a less frequent one, or nothing. At n = 4 it is silent at about 5% more positions than the word model.

**Unexpected: n = 1 scores zero for the letter and word models, but 0.17 for the AST model.** With no context, the letter and word models always predict their most frequent symbol: a space and a newline. Both end the completion immediately, so they suggest nothing. The AST model at n = 1 is a separate unigram per scope (the most common token in imports, in argument lists, and so on), and that alone gets 17% of next tokens right. The syntax tree carries real information, even without any token context.

**Unexpected: edit distance gets worse from n = 1 to n = 2** (letter 4.75 → 13.14, word 9.71 → 11.89). At n = 1 both models suggest nothing, so the edit distance is just the length of the target. At n = 2, greedy generation with a single symbol of context easily gets stuck in a loop. For example, the letter model completes `ret` as `erererererererererer`, and the word model repeats `"", "", "",`, both until the length limit. A long wrong suggestion costs more than no suggestion. So edit distance on its own **rewards staying silent**, and it should be read together with accuracy.

**Laplace smoothing does not change the suggestions.** Adding one to every count keeps the order of the counts the same, so the most likely next token is the same with or without smoothing. The prediction quality is decided by the backoff, not the smoothing. Smoothing matters for the *probabilities* (for example, to compute perplexity), and there Laplace is known to be crude: with V = 14,322 token types it moves a large share of the probability to unseen tokens.

**The syntax metric found a bug.** The first evaluation gave the AST model only 63–68% syntax validity, below the unfiltered word model, which should be impossible for a filtered model. The cause was that the filter fell back to an invalid token when no candidate was valid ([#9](https://github.com/amanwaseem/mini-copilot/issues/9)). After the fix it stops instead, and validity is 100%. Measuring a property that a model is supposed to guarantee turned out to be a useful test of the implementation.

### 7.2 Offline metrics vs the coding experience

The editor session gave the same ranking as the evaluation: the word model first, the AST model second, and about 1 in 4–5 word-model suggestions breaking the syntax. The first-token rates in the editor (29% and 18%) were lower than the evaluation accuracy (36.6% and 28.2%), because a new, short file gives the models less context than a truncated project file, and the script is not from the training projects.

The biggest gap is in **suggestion length**. Accuracy only scores the first token, but the editor shows up to 6 tokens, and one wrong token anywhere makes the whole suggestion unusable. That is why only 4% of word-model suggestions were accepted, although 29% started correctly. A metric closer to the user's experience would be the share of suggestions that are exactly right up to a natural stopping point, or the number of keystrokes saved.

### 7.3 How the results could be improved

**Parameter settings and experimental setup**
- **More test positions.** With 500 positions, settings within ±0.02 cannot be told apart. 5,000 positions would shrink the standard error to about ±0.007 and make the choice of n meaningful.
- **Cross-validation by project.** A single split into 8 training and 6 test projects depends on which projects were drawn. Rotating the test projects (k-fold by project) would give a more reliable estimate and show how much results vary between projects.
- **Top-k accuracy.** Measuring whether the right token is among the top 3 suggestions would show how close the model is when it is wrong, and suits an editor that shows several options.
- **Minimum count for backoff.** The model trusts a long context even if it was seen only once. Backing off unless the context was seen at least 2–3 times would reduce memorized lines from the training projects.

**Algorithm changes**
- **Kneser-Ney smoothing with interpolation.** Instead of using only the longest seen context, mix the predictions of all context lengths, weighted by how reliable each one is. Kneser-Ney is the standard choice for n-gram language models and usually beats both Laplace and simple backoff. It should help most at long n.
- **Use the scope as a feature, not a split.** The AST model could interpolate its scope-specific table with the scope-free table instead of only falling back to it. This keeps the syntax information without losing the data of the other scopes.
- **A cache model for the current file.** Most wrong suggestions use names from the training projects. Mixing in counts from the file being edited would suggest the user's own names, which is very effective for code because names repeat within a file.
- **Better decoding.** Beam search instead of greedy prediction, and stopping a suggestion when the model's confidence drops, would give shorter suggestions that are more often fully right. Combined with the syntax filter, this would also remove the placeholder literals (`""`, `0`) from suggestions.
- **Suggest only between tokens.** 30–38% of suggestions in the editor came while the cursor was halfway through a name, and none was ever right. Using the letter model to complete the current name there, and the word model only between tokens, would combine the strengths of the two.

**Different techniques**
- **More and more varied data.** Many of the training projects are web frameworks and their test suites, so the models often suggest test code. A larger dataset from many kinds of projects would reduce sparsity for all models.
- **Neural language models.** An LSTM or small transformer over the same tokens learns similar contexts from each other and is not limited to exact matches, so it does not suffer from sparsity in the same way. It would cost much more to train, but it is the approach real code completion tools use.

## 8. Testing

The code has 139 unit tests (pytest), run on every push by GitHub Actions. They cover every module with small in-memory corpora, so they run in a few seconds without the dataset. The tests include:
- n-gram counting, Laplace probabilities and backoff
- the 70/30 split
- the syntax fill-in and compliance check
- cursor sampling that skips strings and comments
- the metrics and best-n selection
- the AST filter never breaking a completable prefix
- the editor's key handling, model switching and logging

The model evaluation (Section 5) and the editor session (Section 6) are deterministic, so they reproduce the same numbers when rerun. The README's [Testing](../README.md#testing) section lists the test cases per file and the criteria for each level.

## 9. Limitations

- **Small dataset:** 14 projects and 145k lines of training code, which limits how much long contexts can help.
- **Literals are collapsed** to `<STR>` and `<NUM>`, so suggestions show placeholders instead of real values.
- **Greedy decoding:** suggestions can loop or run on past where they stop being right.
- **No learned representations:** an n-gram model only matches exact contexts and cannot generalize from similar code.
- **Single split and 500 positions:** small differences between settings are within noise.

## 10. Conclusion

Simple n-gram models, trained in seconds on 14 projects, predict the next Python token correctly about a third of the time on projects they have never seen. The word model with n = 8 is the best model (accuracy 0.366). Context helps up to about n = 5, after which data sparsity stops further gains. Adding syntax scopes (the AST model) gives useful information when there is no other context, and its filter guarantees syntax-compliant suggestions. However, it splits the data too thinly and is less accurate. In the editor, the word model was the more helpful of the two, mostly as a hint for the next token rather than as a whole suggestion. Better smoothing, a cache of the current file's names, and shorter, more confident suggestions are the most promising next steps.

## References

- Dataset: the 14 GitHub projects and commits in [`data/sources.csv`](../data/sources.csv)
- Python standard library: `tokenize`, `ast`, `collections`, `tkinter`
- parso (error-tolerant Python parser): https://github.com/davidhalter/parso
- NLTK (`edit_distance`): https://www.nltk.org
- pandas and matplotlib (result tables and charts)
- Jurafsky, D. and Martin, J. H. *Speech and Language Processing*, 3rd ed. draft, Chapter 3: N-gram Language Models (smoothing, backoff and Kneser-Ney)
- Hindle, A., Barr, E., Gabel, M., Su, Z. and Devanbu, P. (2012). On the Naturalness of Software. *ICSE 2012* (n-gram models of source code, cache models)
