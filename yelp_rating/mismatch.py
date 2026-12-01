"""Text-rating disagreement ranking and evaluation.

    python -m yelp_rating.mismatch reviews.jsonl --top 50
    python -m yelp_rating.mismatch --score results/mismatch_flags.csv

1. A text-only TF-IDF logistic model gives out-of-fold probabilities
   (5-fold cross_val_predict) -> no review is judged by a model that
   trained on it.
2. expected stars = probabilities x classes; score = |expected - given|
   x the model's confidence.
3. Reviews with a gap >= --min-gap (default 2.0) go to a CSV, highest
   score first, top N, with an empty "real" column.
4. A person marks each flag y or n; --score reports precision at N.

- A review queue, not an auto-fix: the model points, a person decides.
- The CSV holds review snippets -> it is gitignored.
"""

from __future__ import annotations

import argparse
import csv
import os

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from yelp_rating import features
from yelp_rating.label_aspects import review_id


FIELDS = [
    "rank",
    "id",
    "given_stars",
    "text_says",
    "expected_stars",
    "confidence",
    "score",
    "snippet",
    "real",
]


# ----------------------------------------------------------------------
# OUT-OF-FOLD RATING PROBABILITIES
# ----------------------------------------------------------------------


def text_probabilities(texts, y, seed=0, k=5):
    """Out-of-fold class probabilities from a text-only model."""
    counts = np.bincount(np.asarray(y))[1:]
    k = max(2, min(k, int(counts[counts > 0].min())))
    model = make_pipeline(
        TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=2 if len(texts) >= 50 else 1,
        ),
        LogisticRegression(max_iter=3000, C=4.0),
    )
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    proba = cross_val_predict(model, texts, y, cv=cv, method="predict_proba")
    classes = np.array(sorted(set(np.asarray(y).tolist())))
    return proba, classes


# ----------------------------------------------------------------------
# DISAGREEMENT RANKING
# ----------------------------------------------------------------------


def flag(reviews, top=50, min_gap=2.0, seed=0) -> list[dict]:
    """Score every review and return the top mismatches.

    Args:
        reviews: the raw review dicts.
        top: how many flags to return.
        min_gap: the smallest star gap that counts as a mismatch.
        seed: the fold seed.
    """
    texts = [
        str(features._get(r, "review", "text", default="")) for r in reviews
    ]
    y = np.array([int(features._get(r, "star", "stars")) for r in reviews])
    proba, classes = text_probabilities(texts, y, seed)
    expected = proba @ classes  # expected stars from the text
    predicted = classes[proba.argmax(axis=1)]
    confidence = proba.max(axis=1)
    gap = np.abs(expected - y)
    score = gap * confidence
    order = [i for i in np.argsort(-score) if gap[i] >= min_gap][:top]
    return [
        {
            "rank": k + 1,
            "id": review_id(reviews[i], int(i)),
            "given_stars": int(y[i]),
            "text_says": int(predicted[i]),
            "expected_stars": round(float(expected[i]), 2),
            "confidence": round(float(confidence[i]), 3),
            "score": round(float(score[i]), 3),
            "snippet": " ".join(texts[i].split())[:160],
            "real": "",
        }
        for k, i in enumerate(order)
    ]


def write_csv(rows, path):
    """Write the flags to a CSV with an empty "real" column to fill in."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def score_csv(path) -> dict:
    """Return precision at N from the flags you've marked y or n."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    checked = [r for r in rows if r["real"].strip().lower() in ("y", "n")]
    real = sum(r["real"].strip().lower() == "y" for r in checked)
    return {
        "flagged": len(rows),
        "checked": len(checked),
        "real_mismatches": real,
        "precision": round(real / len(checked), 3) if checked else None,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("reviews", nargs="?")
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--min-gap", type=float, default=2.0)
    ap.add_argument("--out", default="results/mismatch_flags.csv")
    ap.add_argument(
        "--score",
        default=None,
        help="score a CSV whose 'real' column you filled in",
    )
    a = ap.parse_args()
    if a.score:
        print(score_csv(a.score))
    else:
        rows = flag(features.load_reviews(a.reviews), a.top, a.min_gap)
        write_csv(rows, a.out)
        print(
            f"{len(rows)} flags -> {a.out}. Fill the 'real' column with y/n, "
            f"then run --score."
        )
        for r in rows[:5]:
            print(
                f"  #{r['rank']} given {r['given_stars']}, text says "
                f"{r['text_says']}: {r['snippet'][:80]}"
            )
