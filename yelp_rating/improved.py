"""Text and numeric feature pipelines for rating prediction.

    python -m yelp_rating.improved reviews.jsonl [--tune]

Upgrades:
1. TF-IDF over the full vocabulary, 1-2 grams, sublinear TF -> bigrams
   catch negation; sublinear TF damps repeated words.
2. Text and user/business statistics in one model (sparse + scaled).
3. class_weight="balanced" for the ~9:1 positive skew -> aimed at 1-2
   star recall, which the 2022 model's 57% accuracy hid.
4. Linear SVM: the standard strong baseline for sparse text.
5. Gradient boosting on the engineered features only.
6. RoundedRidge: regress the stars, round, clip to 1-5 -> optimizes
   stars off (MAE) instead of treating 4 vs. 5 like 1 vs. 5.
7. tune: GridSearchCV over C, 3 folds.

- compare: replicated and improved models on the same folds, printed
  against the majority-class baseline.
- Every fitted step (TF-IDF, the sentiment lexicon, scalers) sits inside
  the pipeline -> refit per training fold, nothing learned from a test
  fold.
- min_df drops to 1 under 50 reviews, so the tiny sample still fits.
- Not yet run on real data -> no numbers to report.
"""

from __future__ import annotations

import sys

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from yelp_rating import features, train


def build_frame(reviews):
    """One table: review text + the per-row numeric features."""
    return features.build_frame(reviews, full=True)


def _text_plus_numeric(numeric_cols, min_df=2):
    """Combine TF-IDF, the per-fold sentiment score and scaled columns."""
    return ColumnTransformer(
        [
            (
                "sentiment",
                Pipeline(
                    [
                        ("score", features.SentimentScore()),
                        ("scale", StandardScaler()),
                    ]
                ),
                "text",
            ),
            (
                "text",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=min_df,
                    max_features=200_000,
                ),
                "text",
            ),
            ("num", StandardScaler(), numeric_cols),
        ]
    )


class RoundedRidge(BaseEstimator, RegressorMixin):
    """The ordinal model: ridge regression on the stars, rounded to 1-5.

    Being 3 stars off costs more than being 1 star off.
    """

    def __init__(self, alpha=1.0):
        """Set the ridge penalty."""
        self.alpha = alpha

    def fit(self, X, y):
        """Fit a ridge regression on the stars as numbers."""
        self.model_ = Ridge(alpha=self.alpha).fit(X, y)
        return self

    def predict(self, X):
        """Predict, then round and clip to a whole star from 1 to 5."""
        return np.clip(np.rint(self.model_.predict(X)), 1, 5).astype(int)


def build_improved_models(numeric_cols, min_df=2, seed=0):
    """Build every improved model as a scikit-learn pipeline."""

    def pipe(est):
        return Pipeline(
            [
                ("features", _text_plus_numeric(numeric_cols, min_df)),
                ("model", est),
            ]
        )

    return {
        "Logistic, 1-2gram TF-IDF + stats": pipe(
            LogisticRegression(max_iter=3000, C=4.0)
        ),
        "Logistic, same, class-balanced": pipe(
            LogisticRegression(max_iter=3000, C=4.0, class_weight="balanced")
        ),
        "Linear SVM, 1-2gram TF-IDF + stats": pipe(
            LinearSVC(C=0.5, max_iter=10_000)
        ),
        "Ordinal ridge (regress + round)": pipe(RoundedRidge(alpha=1.0)),
        "Gradient boosting, engineered feats": Pipeline(
            [
                ("features", features.engineered(numeric_cols)),
                ("model", HistGradientBoostingClassifier(random_state=seed)),
            ]
        ),
    }


def tune(df, y, numeric_cols, min_df=2):
    """Cross-validated grid search over regularization strength C."""
    search = GridSearchCV(
        Pipeline(
            [
                ("features", _text_plus_numeric(numeric_cols, min_df)),
                ("model", LogisticRegression(max_iter=3000)),
            ]
        ),
        {"model__C": [0.5, 1, 2, 4, 8]},
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=0),
        scoring="accuracy",
        n_jobs=-1,
    )
    search.fit(df, y)
    return search.best_params_, search.best_score_


def _row(name, r, baseline):
    """Format one model's results as a table row."""
    if "error" in r:
        return f"{name:38} (skipped: {r['error'][:30]})"
    return (
        f"{name:38} {r['accuracy']:6.3f} {r['accuracy'] - baseline:+7.3f} "
        f"{r['macro_f1']:8.3f} {r['mae']:6.3f} {r['within_one']:7.3f}"
    )


def compare(reviews, k=5, do_tune=False):
    """Cross-validate the original and improved models on the same folds.

    Args:
        reviews: the raw review dicts.
        k: the number of folds.
        do_tune: True to run the grid search first.
    """
    df, y, numeric_cols = build_frame(reviews)
    min_df = 2 if len(reviews) >= 50 else 1
    baseline = train.majority_class_baseline(y)

    original = train.evaluate(df, y, k=k)
    improved = train.evaluate(
        df, y, k=k, models=build_improved_models(numeric_cols, min_df)
    )

    print(f"\n{len(reviews)} reviews | majority-class baseline {baseline:.3f}")
    print(
        f"{'model':38} {'acc':>6} {'vs base':>7} {'macroF1':>8} "
        f"{'MAE':>6} {'±1 star':>7}"
    )
    print("-- original study, replicated (engineered features only) --")
    for name, r in original.items():
        print(_row(name, r, baseline))
    print("-- improved --")
    for name, r in improved.items():
        print(_row(name, r, baseline))

    best_orig = max(
        (r["accuracy"] for r in original.values() if "accuracy" in r),
        default=0,
    )
    best_new = max(
        (r["accuracy"] for r in improved.values() if "accuracy" in r),
        default=0,
    )
    print(
        f"\nbest original-replication accuracy {best_orig:.3f} -> best "
        f"improved {best_new:.3f} "
        f"({best_new - best_orig:+.3f})"
    )
    if do_tune:
        params, cv_acc = tune(df, y, numeric_cols, min_df)
        print(f"GridSearchCV best {params} with CV accuracy {cv_acc:.3f}")
    return original, improved, baseline


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(
            "usage: python -m yelp_rating.improved reviews.jsonl [--tune]"
        )
    compare(features.load_reviews(sys.argv[1]), do_tune="--tune" in sys.argv)
