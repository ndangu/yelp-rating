# Yelp Review Rating Prediction

[![tests](https://github.com/ndangu/yelp-rating/actions/workflows/ci.yml/badge.svg)](https://github.com/ndangu/yelp-rating/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Predicts a review's 1-5 star rating from its text and from user and business
statistics, as a five-class classification problem, and extends it with AI
features that turn free-text reviews into findings someone can check: topics
with verbatim quotes, and reviews whose text disagrees with their stars.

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

- **Leak-free result: 48.6%** five-class accuracy against a 44.2% majority
  baseline, on 53,845 Yelp Open Dataset restaurant reviews.
- **Two data leaks found and fixed:** the sentiment lexicon is refit inside
  each training fold, and user and business averages leave the predicted
  review out.
- **TF-IDF written from scratch**, pruned to above-mean-weight terms to reduce
  variance; five classifiers compared under k-fold cross-validation.
- **Ordered-class metrics:** MAE, within-one-star and recall per star next to
  accuracy and the majority baseline.
- **AI findings must quote the review word for word**; invalid model answers
  count as wrong and are never cached.
- **58 offline tests**, including checks that no feature learns from the fold
  it's scored on.

## Installation

Requires Python 3.12.

```bash
git clone https://github.com/ndangu/yelp-rating.git
cd yelp-rating
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-dev.txt    # only to run tests and lint
```

## Usage

Run on the synthetic sample (it has a planted signal, so its numbers mean
nothing; it shows the pipeline works):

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

AI features:

```bash
python -m yelp_rating.compare_llm data/sample_reviews.jsonl --fake   # wiring check, no key
python -m yelp_rating.compare_llm reviews.jsonl --n 500 --price-in <$/M> --price-out <$/M>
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

1. **Features:** a hand-built TF-IDF sentiment score, review reactions
   (useful + cool + funny), Elite years, and leave-one-out user and business
   averages.
2. **Models:** logistic regression, LDA, QDA, KNN and a random forest, each
   scored with k-fold cross-validation on text-only and text-plus-statistics
   features.
3. **Metrics:** accuracy against the majority baseline, macro-F1, MAE,
   within-one-star and recall per star.
4. **AI features:** the model sees one review at a time (never the stars or
   statistics), must answer in an exact JSON shape, and any quote that isn't
   in the review is rejected.

More detail:

- [docs/architecture.md](docs/architecture.md): features, models, AI features,
  caching and design decisions
- [docs/results.md](docs/results.md): results, the original project's numbers,
  and what's not measured yet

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
python -m pytest         # 58 tests, synthetic data, no API key
flake8
```

A passing run ends with `58 passed`. Tests cover the TF-IDF math, the lexicon
cutoff (computed by hand), the per-fold lexicon, leave-one-out averages, the
training loop, and the AI features against scripted fake models: output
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

Test and lint tools are pinned in [requirements-dev.txt](requirements-dev.txt).

## Security and data

- **Yelp's terms don't allow redistributing review text,** so the prepared
  data, model caches, hand labels and the mismatch CSV are gitignored; only
  summary results are committed.
- **Model output is untrusted:** it is parsed as an exact JSON shape (`{"stars":
  1-5}`, or topics from a fixed list with quotes) and never reaches a shell, a
  file path or HTML.
- **The model can't invent a finding:** every topic must quote the review, and
  quotes are checked against the text.
- The API key is read from the environment and never committed.

To report a vulnerability, please use GitHub's private reporting
(**Security → Report a vulnerability**) instead of a public issue.

## Scalability

- Training runs in memory; 53,845 reviews fit comfortably on a laptop, and
  the classical models predict 1,000 reviews in under 0.25 s.
- LLM cost grows linearly with reviews, so `compare_llm.py` samples (`--n`),
  runs calls in parallel (`--workers`), and caches validated answers in an
  append-only file, so an interrupted run resumes without paying twice.
- For much larger datasets, TF-IDF would move to sparse, streamed
  vectorization instead of in-memory tables.

## Contributing

1. Create a branch from `main` (`git checkout -b fix/short-description`).
2. Make the change with a test that fails without it. Use synthetic data, never
   real review text.
3. Run `flake8` and `python -m pytest`; both must pass. CI runs them on every
   pull request.
4. Write commit messages with a short imperative subject, such as
   "Refit the lexicon inside each fold".
5. Open a pull request that says what changed and how you tested it.

Code style is PEP 8 at 79 characters with Google-style docstrings, enforced by
the rules in [.flake8](.flake8).

## Limitations

- Only the leak-free classical result has run on real data; the upgraded
  models, LLM comparison, topic extraction and mismatch flags have tests but
  no real numbers yet.
- Leave-one-out averages still use other reviews from any date, including
  later ones; a time-based split would need review dates.
- The original class dataset is no longer available, so the rebuild uses
  Yelp Open Dataset reviews from different cities.

## Credits

- The original analysis was a team project for UCLA STAT 101C (2022, three
  students). This rebuild, the leak fixes, the tests and the AI features were
  done individually in 2026.
- Built with AI pair programming (Claude).

## License

[MIT](LICENSE)
