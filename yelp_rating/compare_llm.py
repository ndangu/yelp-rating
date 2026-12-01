"""Classical and model-assisted rating comparison on a shared split.

    python -m yelp_rating.compare_llm reviews.jsonl --n 500 --price-in 1 \
        --price-out 5
    python -m yelp_rating.compare_llm sample_reviews.jsonl --fake

Question: train a cheap model or call an LLM? -> accuracy, cost and
speed side by side, on identical data.

- Split: one stratified split, fixed seed; --n caps the test set and so
  the LLM's cost. Classical models train on the rest.
- Fairness: the LLM sees only text -> the headline comparison is with
  the text-only TF-IDF model; the text + stats models are shown too.
- Invalid LLM answers count as wrong, not dropped.
- Metrics: accuracy, macro-F1, MAE, within one star, recall per star
  (2-star recall was the 2022 model's weak spot), invalid outputs.
- Cost reported twice: per review for the model, from each answer's
  recorded call (a cached rerun shows the same cost per 1,000), and
  this_run: calls made, tokens paid, cache hits, lookup latency.
- Cache: results/llm_cache.jsonl by default, or --cache.
- --fake: a keyword-counting stub, no API key; its numbers say nothing
  about any model. It caches in memory unless --cache names a file.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from yelp_rating import features, improved, train
from yelp_rating.llm import DEFAULT_MODEL, ClaudeClient, DiskCache, percentile
from yelp_rating.rater import rate_many


DEFAULT_CACHE = "results/llm_cache.jsonl"
POSITIVE = {
    "amazing",
    "delicious",
    "excellent",
    "friendly",
    "great",
    "wonderful",
    "love",
    "best",
    "clean",
}
NEGATIVE = {
    "awful",
    "bad",
    "rude",
    "worst",
    "disappointing",
    "slow",
    "terrible",
    "overpriced",
    "dirty",
}


class KeywordStub:
    """The --fake model: counts positive and negative words.

    Deterministic and free; it is not a model.
    """

    model = "keyword stub (fake, not a model)"

    def complete(self, system, user, max_tokens=20):
        """Return the stars the word counts suggest, as JSON."""
        words = user.lower().split()
        score = sum(w.strip(".,!") in POSITIVE for w in words) - sum(
            w.strip(".,!") in NEGATIVE for w in words
        )
        return json.dumps({"stars": int(np.clip(3 + score, 1, 5))})


# ----------------------------------------------------------------------
# SHARED EVALUATION SPLIT
# ----------------------------------------------------------------------


def split(y, n_test: int, seed: int = 0):
    """Return stratified train and test indexes, the test set capped at n."""
    idx = np.arange(len(y))
    n_test = min(n_test, len(y) // 2)
    counts = y.value_counts()
    strat = y if counts.min() >= 2 else None
    train_idx, test_idx = train_test_split(
        idx, test_size=n_test, stratify=strat, random_state=seed
    )
    return np.sort(train_idx), np.sort(test_idx)


# ----------------------------------------------------------------------
# EVALUATION METRICS
# ----------------------------------------------------------------------


def per_class_recall(y_true, y_pred) -> dict:
    """Return the recall for each star rating."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        int(c): round(float((y_pred[y_true == c] == c).mean()), 3)
        for c in sorted(set(y_true.tolist()))
    }


# ----------------------------------------------------------------------
# CLASSICAL BASELINES
# ----------------------------------------------------------------------


def classical_models(numeric_cols, min_df):
    """Build the two TF-IDF models: text only, and text plus statistics."""
    text_only = Pipeline(
        [
            (
                "sel",
                improved.ColumnTransformer(
                    [
                        (
                            "text",
                            TfidfVectorizer(
                                ngram_range=(1, 2),
                                sublinear_tf=True,
                                min_df=min_df,
                                max_features=200_000,
                            ),
                            "text",
                        )
                    ]
                ),
            ),
            ("model", LogisticRegression(max_iter=3000, C=4.0)),
        ]
    )
    full = improved.build_improved_models(numeric_cols, min_df)
    return {
        "TF-IDF text only (logistic)": text_only,
        "TF-IDF + user/business stats (logistic)": full[
            "Logistic, 1-2gram TF-IDF + stats"
        ],
        "TF-IDF + stats, class-balanced": full[
            "Logistic, same, class-balanced"
        ],
    }


def summarize(y_true, pred, extra=None) -> dict:
    """Compute every metric for one model's predictions.

    Args:
        y_true: the real stars.
        pred: predicted stars; None for an invalid output (counted wrong).
        extra: more fields to add, like cost and latency.
    """
    ok = [p is not None for p in pred]
    filled = [
        p if p is not None else 0 for p in pred
    ]  # invalid = always wrong
    s = train.score(y_true, filled)
    s.pop("confusion", None)
    out = {k: round(float(v), 4) for k, v in s.items()}
    out["recall_by_star"] = per_class_recall(y_true, filled)
    out["invalid_outputs"] = int(len(ok) - sum(ok))
    return {**out, **(extra or {})}


def _dollars(tokens_in, tokens_out, price_in, price_out, fake):
    """Return the dollars for some tokens, or None without prices."""
    if price_in is None or price_out is None or fake:
        return None
    return (tokens_in * price_in + tokens_out * price_out) / 1_000_000


def _ms(secs, p):
    """Return the p-th percentile of seconds, in milliseconds."""
    v = percentile(secs, p)
    return None if v is None else round(v * 1000, 3)


def model_cost(rated, price_in, price_out, fake) -> dict:
    """Cost and latency per review for the model itself.

    Uses each answer's recorded call, so a fully cached re-run reports the
    same cost per 1,000 reviews as the run that paid for it.
    """
    tokens_in = sum(r["in"] for r in rated)
    tokens_out = sum(r["out"] for r in rated)
    cost = _dollars(tokens_in, tokens_out, price_in, price_out, fake)
    secs = [r["secs"] for r in rated if r["secs"]]
    return {
        "tokens_per_review": round((tokens_in + tokens_out) / len(rated), 1),
        "cost_per_1k_reviews_usd": round(cost / len(rated) * 1000, 4)
        if cost is not None
        else None,
        "latency_ms_p50": _ms(secs, 50),
        "latency_ms_p95": _ms(secs, 95),
    }


def this_run_cost(rated, wall, cache, price_in, price_out, fake) -> dict:
    """What this run actually spent: calls made, tokens paid, cache hits."""
    paid = [r for r in rated if not r["cached"]]
    tokens_in = sum(r["in"] for r in paid)
    tokens_out = sum(r["out"] for r in paid)
    hit_secs = [r["secs_this_run"] for r in rated if r["cached"]]
    return {
        "model_calls": sum(r["attempts"] for r in paid),
        "cache_hits": len(rated) - len(paid),
        "hit_rate": round((len(rated) - len(paid)) / len(rated), 4),
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost_usd": _dollars(tokens_in, tokens_out, price_in, price_out, fake),
        "cache_lookup_ms_p50": _ms(hit_secs, 50),
        "cache_lookup_ms_p95": _ms(hit_secs, 95),
        "cache_lines_skipped_on_load": cache.skipped_lines,
        "wall_seconds": round(wall, 3),
    }


# ----------------------------------------------------------------------
# MODEL COMPARISON
# ----------------------------------------------------------------------


def run(
    path,
    n=500,
    seed=0,
    fake=False,
    model=None,
    price_in=None,
    price_out=None,
    workers=4,
    cache_path=None,
):
    """Train the classical models, rate the same test reviews with the LLM.

    cache_path None means results/llm_cache.jsonl for a real model and
    memory only for --fake.

    Returns:
        every model's metrics, the split sizes and the baseline.
    """
    reviews = features.load_reviews(path)
    df, y, numeric_cols = improved.build_frame(reviews)
    tr, te = split(y, n, seed)
    min_df = 2 if len(tr) >= 50 else 1
    results = {}

    for name, pipe in classical_models(numeric_cols, min_df).items():
        t0 = time.perf_counter()
        pipe.fit(df.iloc[tr], y.iloc[tr])
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        pred = pipe.predict(df.iloc[te])
        per_1k_ms = (time.perf_counter() - t0) * 1000 / len(te) * 1000
        results[name] = summarize(
            y.iloc[te],
            list(pred),
            {
                "train_seconds": round(fit_s, 2),
                "predict_ms_per_1k": round(per_1k_ms, 1),
                "sees": "text" if "text only" in name else "text + stats",
            },
        )

    if cache_path is None and not fake:
        cache_path = DEFAULT_CACHE
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    llm = KeywordStub() if fake else ClaudeClient(model=model)
    label = KeywordStub.model if fake else (model or DEFAULT_MODEL)
    cache = DiskCache(cache_path)
    t0 = time.perf_counter()
    rated = rate_many(
        df["text"].iloc[te].tolist(), llm, cache, model=label, workers=workers
    )
    wall = time.perf_counter() - t0
    results[f"LLM: {label}"] = summarize(
        y.iloc[te],
        [r["stars"] for r in rated],
        {
            "sees": "text",
            "first_try_valid": round(
                sum(
                    r["attempts"] == 1 and r["stars"] is not None
                    for r in rated
                )
                / len(rated),
                4,
            ),
            **model_cost(rated, price_in, price_out, fake),
            "this_run": this_run_cost(
                rated, wall, cache, price_in, price_out, fake
            ),
        },
    )

    out = {
        "data": os.path.basename(path),
        "reviews": len(reviews),
        "train": len(tr),
        "test": len(te),
        "majority_baseline": round(
            float(train.majority_class_baseline(y.iloc[te])), 4
        ),
        "seed": seed,
        "fake": fake,
        "results": results,
    }
    return out


def print_table(out):
    """Print the comparison as a table."""
    print(
        f"\n{out['data']}: {out['reviews']} reviews, train {out['train']}, "
        f"test {out['test']}, "
        f"majority baseline {out['majority_baseline']:.3f}"
    )
    print(
        f"{'model':48} {'sees':12} {'acc':>6} {'macF1':>6} {'MAE':>5} "
        f"{'±1':>6} {'2★ rec':>6} {'$/1k':>7}"
    )
    for name, r in out["results"].items():
        cost = r.get("cost_per_1k_reviews_usd")
        print(
            f"{name[:48]:48} {r['sees']:12} {r['accuracy']:6.3f} "
            f"{r['macro_f1']:6.3f} {r['mae']:5.2f} "
            f"{r['within_one']:6.3f} {r['recall_by_star'].get(2, 0):6.3f} "
            f"{f'{cost:.3f}' if cost is not None else '-':>7}"
        )
    for r in out["results"].values():
        if "this_run" in r:
            t = r["this_run"]
            print(
                f"\nthis run: {t['model_calls']} model calls, "
                f"{t['cache_hits']} cache hits, "
                f"{t['tokens_in'] + t['tokens_out']} tokens paid, "
                f"cache lookup p50 {t['cache_lookup_ms_p50']} ms"
            )
    if out["fake"]:
        print(
            "\n(--fake: the 'LLM' row is a keyword stub; "
            "its numbers mean nothing.)"
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument(
        "--n", type=int, default=500, help="test reviews (caps LLM cost)"
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument(
        "--price-in",
        type=float,
        default=None,
        help="$ per million input tokens",
    )
    ap.add_argument(
        "--price-out",
        type=float,
        default=None,
        help="$ per million output tokens",
    )
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument(
        "--cache",
        default=None,
        help=f"answer cache file (default {DEFAULT_CACHE}; memory for --fake)",
    )
    a = ap.parse_args()
    result = run(
        a.path,
        a.n,
        a.seed,
        a.fake,
        a.model,
        a.price_in,
        a.price_out,
        a.workers,
        a.cache,
    )
    os.makedirs("results", exist_ok=True)
    name = (
        "results/llm_vs_classical_fake.json"
        if a.fake
        else "results/llm_vs_classical.json"
    )
    with open(name, "w") as f:
        json.dump(result, f, indent=2)
    print_table(result)
    print(f"\nsaved {name}")
