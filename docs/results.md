# Results

[README](../README.md) · [Architecture](architecture.md)

## Revised classical baseline (2026)

Logistic regression with leave-one-out user and business averages, on 53,845
Yelp Open Dataset restaurant reviews (`prepare_yelp.py --limit 53845`, then
`train.py`): **48.6% five-class accuracy against a 44.2% majority baseline.**

The improvement over the majority baseline is 4.4 percentage points. The
rebuild uses reviews from different cities than the original dataset, so
these results are not a controlled before-and-after comparison.

## Original project (2022)

Logistic regression with user and business statistics, 10,769 held-out
reviews, recomputed from the original report's confusion matrix:

| Metric | Value |
|---|---|
| Exact five-class accuracy | 57.0% (majority baseline 39.4%, +17.5 points) |
| Within one star | 93.6% |
| Mean absolute error | 0.51 stars |
| 1-star / 2-star recall | 43.6% / 24.6% |

The class dataset's user and business averages likely included each review's
own star, as Yelp's do, so 57% may be optimistic. Use the 48.6% result for the revised pipeline. It addresses the identified
self-rating and lexicon-fitting leakage paths, but the leave-one-out
aggregates can still include other held-out or later ratings.

## Pending real-data evaluation

The upgraded models, the LLM comparison, topic extraction and mismatch flags
have tests but no recorded real-data metrics. The evaluation workflow is: `improved.py`,
`compare_llm.py --n 500`, label ~100 reviews and run `eval_aspects.py`, then
check the top 50 from `mismatch.py`.

## Synthetic fixtures and reproducibility

`data/sample_reviews.jsonl` is synthetic data with an intentionally embedded signal. Use it to verify
pipeline execution, not to estimate accuracy on real reviews.
`results/llm_vs_classical_fake.json` is an integration check on that sample using a keyword test double, not
a measured LLM result.
