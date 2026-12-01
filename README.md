# Yelp Review Rating Prediction

[![tests](https://github.com/ndangu/yelp-rating/actions/workflows/ci.yml/badge.svg)](https://github.com/ndangu/yelp-rating/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A machine learning project that predicts Yelp star ratings and identifies
disagreements between review text and recorded ratings.

The five-class predictor uses a custom TF-IDF sentiment feature and review
statistics to compare classical classifiers under cross-validation. The
project also supports text-only LLM rating evaluation and aspect extraction
with supporting quotations. Rating discrepancies are flagged for manual review.

```
reviews.jsonl -> features (TF-IDF sentiment from scratch, reactions, elite years,
                           leave-one-out user and business averages)
              -> 5 classifiers x k-fold cross-validation
              -> accuracy, lift over baseline, macro-F1, MAE, confusion matrix
```

**Contents:** [Features](#features) · [Installation](#installation) ·
[Usage](#usage) · [How it works](#how-it-works) ·
[Project structure](#project-structure) · [Testing](#testing) ·
[Dependencies](#dependencies) · [Security and data](#security-and-data) ·
[Scalability](#scalability) · [Contributing](#contributing) ·
[Limitations](#limitations) · [License](#license)

## Features

- **Rating prediction:** compare five classifiers using reduced and full feature sets under k-fold cross-validation. The
  reduced set includes text, reactions and Elite years.
- **Leakage mitigation:** fit the sentiment lexicon inside each training fold
  and exclude the target review from its user and business rating averages.
- **Interpretable features:** implement TF-IDF directly and retain
  above-mean-weight terms; compare ordered-class metrics alongside accuracy.
- **LLM evaluation:** compare text-only rating predictions on a shared held-out
  set; validate structured output and count invalid responses as failures.
- **Review analysis:** extract aspects and sentiment with supporting review
  quotations; rank text/rating discrepancies for human confirmation.

### Evaluation results

The 2026 rebuild achieved **48.6% exact five-class accuracy** against a
44.2% majority-class baseline on 53,845 Yelp Open Dataset restaurant reviews
(+4.4 percentage points). The result addresses two identified leakage paths;
leave-one-out statistics are not necessarily temporally available. See
[results](docs/results.md) for the historical comparison and remaining work.

## Installation

Requires Python 3.12.

```bash
git clone https://github.com/ndangu/yelp-rating.git
cd yelp-rating
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-dev.txt    # development dependencies
```

## Usage

Run on the synthetic sample (the synthetic data contains an intentionally embedded signal; it verifies
pipeline execution, not predictive performance):

```bash
python -m yelp_rating.train data/sample_reviews.jsonl
```

On real data, build a dataset from the free
[Yelp Open Dataset](https://www.yelp.com/dataset) (restaurants only, with
leave-one-out averages), then train:

```bash
python -m yelp_rating.prepare_yelp path/to/yelp_dataset reviews.jsonl --limit 53845
python -m yelp_rating.train reviews.jsonl
python -m yelp_rating.improved reviews.jsonl --tune
```

AI features (set `PRICE_IN` and `PRICE_OUT` to the model's USD prices per
million input and output tokens before running the real comparison):

```bash
python -m yelp_rating.compare_llm data/sample_reviews.jsonl --fake   # wiring check, no key
python -m yelp_rating.compare_llm reviews.jsonl --n 500 --price-in "$PRICE_IN" --price-out "$PRICE_OUT"
python -m yelp_rating.label_aspects reviews.jsonl labels.jsonl --n 100
python -m yelp_rating.eval_aspects labels.jsonl
python -m yelp_rating.mismatch reviews.jsonl --top 50                # -> results/mismatch_flags.csv
```

### Configuration

| Setting | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | unset | Needed only for the AI features |
| `YELP_MODEL` | `claude-haiku-5-5` | Model for rating and topics (`--model` overrides) |
| `--workers` | `4` | Parallel model calls in `compare_llm.py` |

## How it works

1. Build TF-IDF sentiment, combined reaction counts, Elite years, and
   leave-one-out user and business rating averages.
2. Fit logistic regression, linear and quadratic discriminant analysis,
   k-nearest neighbors and random forest models using k-fold cross-validation.
   The full feature set adds user and business average ratings, user review
   count and fan count.
   Refit the sentiment lexicon within each training fold.
3. Report accuracy, majority-baseline lift, macro-F1, mean absolute error
   (MAE), within-one-star accuracy and per-class recall.
4. For LLM features, submit individual review text without ratings or user
   and business statistics. Validate output shape and supporting quotations
   before accepting results.

See [architecture](docs/architecture.md) for feature construction, model
boundaries and caching, and [results](docs/results.md) for the evaluation
scope and limitations.

## Project structure

```
yelp-rating/
├── yelp_rating/         features, TF-IDF, models, LLM comparison, aspects, mismatch
├── data/                synthetic sample reviews (real data stays out of git)
├── results/             saved summary results
├── tests/               pytest suite on synthetic data
├── docs/                architecture, results
├── requirements.txt     runtime dependencies
└── requirements-dev.txt test and lint tools
```

## Testing

```bash
python -m pytest         # synthetic data, no API key
flake8
```

The recorded passing run reports `58 passed`. Tests cover the TF-IDF math, the lexicon
cutoff (computed by hand), the per-fold lexicon, leave-one-out averages, the
training loop, and the AI features against scripted model test doubles: output
validation, the repair round, quote checking, the cache and out-of-fold
scoring. GitHub Actions runs flake8 and the tests on every push and pull
request.

## Dependencies

| Package | Version | Used for |
|---|---|---|
| [NumPy](https://numpy.org/) | ≥ 1.26 | Numerics |
| [pandas](https://pandas.pydata.org/) | ≥ 2.0 | Loading and features |
| [scikit-learn](https://scikit-learn.org/) | ≥ 1.3 | Classifiers and cross-validation |
| [anthropic](https://github.com/anthropics/anthropic-sdk-python) | ≥ 0.40 | Optional AI features |

Development dependencies are listed in [requirements-dev.txt](requirements-dev.txt).

## Security and data

- **Yelp's terms do not allow redistributing review text,** so the prepared
  data, model caches, hand labels and the mismatch CSV are gitignored; only
  summary results are committed.
- **Model output is untrusted:** it is parsed as an exact JSON shape (`{"stars":
  1-5}`, or topics from a fixed list with quotes) and never reaches a shell, a
  file path or HTML.
- **Evidence checks:** each topic must include a quotation checked against the review. This
  validates evidence presence, not the correctness of its interpretation.
- The API key is read from the environment and never committed.

Report vulnerabilities privately through **Security → Report a vulnerability**
on GitHub. Do not include sensitive details in public issues.

## Scalability

- Training runs in memory; the recorded workload contains 53,845 reviews. The reported classical
  prediction benchmark processed 1,000 reviews in under 0.25 s.
- LLM cost grows linearly with reviews, so `compare_llm.py` samples (`--n`),
  runs calls in parallel (`--workers`), and caches validated answers in an
  append-only file with OS-level locking. Concurrent writers can share the
  cache, and interrupted runs can reuse previously saved answers.
- For much larger datasets, TF-IDF would move to sparse, streamed
  vectorization instead of in-memory tables.

## Contributing

Use synthetic review fixtures; do not commit Yelp review text or derived
private data. Add regression tests for feature fitting, split isolation,
metrics or model validation changes. Run `flake8` and `python -m pytest` before
opening a pull request. Document changes to the evaluation protocol alongside
reported metrics.

Follow the repository's [.flake8](.flake8) configuration (79-character line
limit, subject to configured exemptions) and Google-style docstrings.

## Limitations

- Only the revised classical baseline has been evaluated on real data; the upgraded
  models, LLM comparison, topic extraction and mismatch flags have tests but
  no recorded real-data evaluation.
- Leave-one-out averages still use other reviews from any date, including
  later ones; a time-based split would need review dates.
- The original course dataset is no longer available, so the rebuild uses
  Yelp Open Dataset reviews from different cities.

## Credits

- The original analysis was a team project for UCLA STAT 101C (2022, three
  students). This rebuild, the leak fixes, the tests and the AI features were
  done individually in 2026.

## License

[MIT](LICENSE)
