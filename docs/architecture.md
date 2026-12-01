# Architecture

Two parts share one dataset: a classical rating predictor (TF-IDF and review
statistics → five classifiers under k-fold cross-validation), and AI features
built so every output can be checked against the review it came from.

```
reviews.jsonl -> features (TF-IDF sentiment from scratch, reactions, elite years,
                           leave-one-out user and business averages)
              -> 5 classifiers x k-fold cross-validation
              -> accuracy, lift over baseline, macro-F1, MAE, confusion matrix
```

## Classical pipeline

1. **Features** (`tfidf.py`, `features.py`): term frequency, inverse document
   frequency and their product, computed by hand rather than with a library
   vectorizer; a sentiment score from a lexicon pruned to above-mean-weight
   terms, learned inside each training fold; useful + cool + funny as one
   reactions count; years as Elite; and the user's and business's averages of
   their *other* reviews.
2. **Models** (`train.py`): L2-regularized logistic regression, LDA, QDA, KNN
   and a random forest, each scored with k-fold cross-validation, on text-only
   and text-plus-statistics features.
3. **Upgrades** (`improved.py`): 1-2 gram TF-IDF, class weights for the ~9:1
   skew, a linear SVM, gradient boosting, ordinal ridge (predict, then round)
   and a grid search over regularization.

| Decision | Why |
|---|---|
| TF-IDF by hand | To understand and control the weighting instead of trusting a default |
| Keep only above-mean-weight terms | Fewer, stronger features; less variance |
| Lexicon refit inside each training fold | A test review must not shape its own feature (tested) |
| Leave-one-out user and business averages | Yelp's own averages include the review being predicted |
| Compare generative and discriminative models | LDA and logistic regression fit linear boundaries, QDA and KNN don't; how they compare says something about the data's shape |
| k-fold cross-validation instead of one split | One split can be lucky; k folds give a spread |
| Report MAE and within-one-star, not just accuracy | Stars are ordered: guessing 4 for a 5 is better than guessing 1 |

## AI features

- `compare_llm.py` (with `rater.py`): an LLM against the classical models on
  the same held-out reviews, with accuracy, macro-F1, MAE, recall per star,
  invalid outputs, cost per 1,000 reviews and latency.
- `aspects.py`: topics (food, service, price, wait, cleanliness, ambiance) with
  a sentiment and a quote. A quote that isn't in the review is rejected.
  `eval_aspects.py` scores topics against hand labels (`label_aspects.py`).
- `mismatch.py`: reviews whose text disagrees with their stars ("worst meal
  ever", 5 stars), scored out of fold, for a person to confirm.

Both model calls go through `llm.py`:

```
review text (cut at 4,000 chars for the rater)
  -> key = sha256(model, prompt version, system prompt, max tokens, text)
  -> cache hit?  yes: stored answer, 0 tokens
                 no:  Claude, 30 s timeout, no retries, thinking off
                      -> first JSON object in the reply -> validate
                         ok:  cache it, use it
                         bad: one repair call with the error message
                              still bad: counted as a miss, NOT cached
```

The model sees the system prompt and one review: never the stars, the user or
business statistics, other reviews, or the hand labels. It can only answer
with JSON: exactly `{"stars": 1-5}`, or topics and sentiments from a fixed
list, each with a quote that must appear in the review (ignoring case and
spacing). The reply is only parsed and checked; it never reaches a shell, a
file path or HTML.

| Decision | Why |
|---|---|
| The LLM sees only the text | A fair comparison is LLM vs. the text-only model |
| Exact output shape | Extra keys mean the model drifted; reject instead of guessing |
| One repair round that quotes the validation error | Fixes a format slip for one more call; a second failure is a counted miss |
| Invalid answers count as wrong | Dropping them would make the model look better than it is |
| Every finding must quote the review | The model can't invent a complaint |
| 30 s timeout, `max_retries=0` | A timeout or rate limit stops the run loudly instead of spending quietly; finished answers are cached, so a re-run resumes |
| Cache only validated answers; key includes the system prompt text | A bad reply is never served again; editing the prompt without bumping the version still misses |
| Append-only JSON lines, one `O_APPEND` write per answer, bad lines skipped | Threads or two runs can share one file; a killed run costs at most one repeated call |

## Cost and caching

Every call records input tokens, output tokens and seconds; `compare_llm.py`
reports cost per 1,000 reviews and latency p50/p95, plus what this run paid
(`this_run`: calls made, cache hits, tokens, dollars). Offline, with a keyword
stub instead of a model (100 test reviews, one shared cache file):

| Run | Model calls | Cache hits |
|---|---|---|
| First | 100 | 0 |
| Second | 0 | 100 |

A hit took 0.007 ms p50 and 0.023 ms p95. Caches hold review-derived data, so
they stay out of git.
