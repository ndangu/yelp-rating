# Results

## Leak-free rebuild (2026)

Logistic regression with leave-one-out user and business averages, on 53,845
Yelp Open Dataset restaurant reviews (`prepare_yelp.py --limit 53845`, then
`train.py`): **48.6% five-class accuracy against a 44.2% majority baseline.**

These reviews come from different cities than the original class dataset, so
quote this result as "on 53,845 Yelp Open Dataset restaurant reviews."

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
own star, as Yelp's do, so 57% may be optimistic. The leak-free 48.6% is the
number that stands.

## Not measured yet

The upgraded models, the LLM comparison, topic extraction and mismatch flags
have tests but no real-data numbers. To get them, in order: `improved.py`,
`compare_llm.py --n 500`, label ~100 reviews and run `eval_aspects.py`, then
check the top 50 from `mismatch.py`.

## Sample data

`data/sample_reviews.jsonl` is synthetic data with a planted signal, so the
code runs out of the box; its accuracy numbers mean nothing.
`results/llm_vs_classical_fake.json` is a wiring check on that sample with a
keyword stub, not a model.
