# Architecture

The project separates classical rating prediction from model-assisted
review analysis. The classical pipeline compares classifiers using TF-IDF
and review statistics; the AI pipeline evaluates text-only ratings and
extracts evidence-backed aspects. Both use explicit evaluation protocols.

```
reviews.jsonl -> features (TF-IDF sentiment from scratch, reactions, elite years,
                           leave-one-out user and business averages)
              -> 5 classifiers x k-fold cross-validation
              -> accuracy, lift over baseline, macro-F1, MAE, confusion matrix
```

[README](../README.md) · [Evaluation results](results.md)

## Classical pipeline

1. **Features** (`tfidf.py`, `features.py`): term frequency, inverse document
   frequency and their product, computed by hand rather than with a library
   vectorizer; a sentiment score from a lexicon pruned to above-mean-weight
   terms, learned inside each training fold; useful + cool + funny as one
   reactions count; years as Elite; and the user's and business's averages of
   their *other* reviews.
2. **Models** (`train.py`): L2-regularized logistic regression, LDA, QDA, KNN
   and a random forest, each scored with k-fold cross-validation, on reduced and full feature sets. The reduced set includes reactions and
   Elite years alongside text; the full set adds average ratings, user
   review count and fan count.
3. **Upgrades** (`improved.py`): 1-2 gram TF-IDF, class weights for the ~9:1
   skew, a linear SVM, gradient boosting, ordinal ridge (predict, then round)
   and a grid search over regularization.

| Decision | Why |
|---|---|
| Direct TF-IDF implementation | Expose term weighting and lexicon construction for inspection and testing |
| Keep only above-mean-weight terms | Reduce feature dimensionality; the effect on variance is empirical |
| Lexicon refit inside each training fold | Prevent held-out review text from influencing its fold's fitted lexicon (tested) |
| Leave-one-out user and business averages | Exclude the target rating from its aggregate features; other held-out and later ratings may still contribute |
| Compare classifiers with different inductive biases | Compare linear, quadratic, neighborhood-based and ensemble decision boundaries |
| k-fold cross-validation instead of one split | Evaluate across multiple partitions rather than rely on a single split |
| Report MAE and within-one-star, not just accuracy | Ordinal metrics distinguish a one-star error from a four-star error |

## AI features

- `compare_llm.py` (with `rater.py`): an LLM against classical text-only and statistics-augmented models on
  the same held-out reviews, with accuracy, macro-F1, MAE, recall per star,
  invalid outputs, cost per 1,000 reviews and latency.
- `aspects.py`: topics (food, service, price, wait, cleanliness, ambiance) with
  a sentiment and a quote. A quote that is not in the review is rejected.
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

The model receives the system prompt and a single review, without its
recorded rating, user/business statistics, other reviews or hand labels. It can only answer
with JSON: exactly `{"stars": 1-5}`, or topics and sentiments from a fixed
list, each with a quote that must appear in the review (ignoring case and
spacing). The reply is only parsed and checked; it never reaches a shell, a
file path or HTML.

| Decision | Why |
|---|---|
| The LLM sees only the text | A fair comparison is LLM vs. the text-only model |
| Exact output shape | Reject responses outside the defined output contract |
| One repair round that quotes the validation error | Supply validator feedback once; count a second invalid output as a failure |
| Invalid answers count as wrong | Retain failures in the evaluation denominator |
| Every finding must quote the review | Require textual evidence; a matching quote does not prove the assigned aspect or sentiment |
| 30 s timeout, `max_retries=0` | Expose transport failures without automatic retries; reuse completed responses on restart |
| Cache only validated answers; key includes the system prompt text | Exclude invalid replies and invalidate entries when prompt content changes |
| Append-only JSON lines, one `O_APPEND` write under an OS file lock per answer | Serialize writes from threads or separate runs sharing the cache; skip malformed records after interruption without discarding earlier answers |

## Cost and caching

Every call records input tokens, output tokens and seconds; `compare_llm.py`
reports cost per 1,000 reviews and latency p50/p95, plus what this run paid
(`this_run`: calls made, cache hits, tokens, dollars). Offline, with a keyword
test double instead of a model (100 test reviews, one shared cache file):

| Run | Model calls | Cache hits |
|---|---|---|
| First | 100 | 0 |
| Second | 0 | 100 |

A hit took 0.007 ms p50 and 0.023 ms p95. Caches hold review-derived data, so
they stay out of git.

## Evaluation boundary

The leave-one-out aggregates are computed from other reviews in the source
corpus, not exclusively from each training fold or from reviews available
before the target review. They remove direct self-rating leakage but do not
establish prospective prediction performance. A chronological evaluation
would require timestamps and features restricted to information available
at prediction time.
