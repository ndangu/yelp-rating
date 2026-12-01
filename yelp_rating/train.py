"""Classical rating model training and cross-validation metrics.

    python -m yelp_rating.train reviews.jsonl [pos_words.txt neg_words.txt]

- Models: L2 logistic regression, LDA, QDA (reg_param 0.1), KNN (k=15),
  random forest (200 trees); all but the forest are scaled first.
- k folds instead of the 2022 project's single 80/20 split -> a number
  cannot come from one lucky split. Folds are capped at the smallest
  class count so every fold stays stratified.
- score: accuracy, MSE, MAE, within one star, macro-F1, confusion
  matrix. Stars are ordered, so how far off matters, not only hit/miss.
- majority_class_baseline: the bar every model is printed against.
- Every model is a pipeline: the sentiment lexicon is refit inside each
  training fold (features.engineered) -> the test fold never shapes it.
- evaluate stores a model's exception as {"error"} (e.g. QDA's singular
  covariance on tiny data) instead of stopping the run.
- The script runs text-only and full features, then prints
  random-forest feature importance.
"""

from __future__ import annotations

import sys

from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_squared_error,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from yelp_rating import features


# ----------------------------------------------------------------------
# MODEL CONFIGURATION
# ----------------------------------------------------------------------


def build_models(seed: int = 0, numeric_cols=(), sentiment_words=None):
    """The five classifiers, each behind the per-fold feature step.

    Scaling matters for the distance/linear models, so those get a scaler
    after the features; trees are scale-invariant.
    """

    def pipe(*steps):
        return make_pipeline(
            features.engineered(numeric_cols, sentiment_words), *steps
        )

    return {
        "Logistic Regression (L2)": pipe(
            StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)
        ),
        "LDA": pipe(StandardScaler(), LinearDiscriminantAnalysis()),
        "QDA": pipe(
            StandardScaler(), QuadraticDiscriminantAnalysis(reg_param=0.1)
        ),
        "KNN": pipe(StandardScaler(), KNeighborsClassifier(n_neighbors=15)),
        "Random Forest": pipe(
            RandomForestClassifier(n_estimators=200, random_state=seed)
        ),
    }


def _n_folds(y, k):
    """Cap folds at the smallest class count so every fold is stratifiable."""
    min_class = int(y.value_counts().min())
    return max(2, min(k, min_class))


# ----------------------------------------------------------------------
# ORDINAL AND CLASSIFICATION METRICS
# ----------------------------------------------------------------------


def score(y, pred) -> dict:
    """All metrics for one set of predictions.

    Stars are ordinal, so beyond exact-match accuracy we report MAE (average
    stars off) and within-one-star accuracy (|pred - true| <= 1), the standard,
    more honest view of an ordinal rating model.
    """
    import numpy as np

    y_arr, p_arr = np.asarray(y), np.asarray(pred)
    err = np.abs(y_arr - p_arr)
    return {
        "accuracy": accuracy_score(y_arr, p_arr),
        "mse": mean_squared_error(y_arr, p_arr),
        "mae": float(err.mean()),
        "within_one": float((err <= 1).mean()),
        "macro_f1": f1_score(y_arr, p_arr, average="macro"),
        "confusion": confusion_matrix(y_arr, p_arr).tolist(),
    }


# ----------------------------------------------------------------------
# CROSS-VALIDATION
# ----------------------------------------------------------------------


def evaluate(X, y, k: int = 5, seed: int = 0, models=None) -> dict:
    """Cross-validate every model; a model's error is captured, not raised.

    Args:
        X: the frame from features.build_frame (text + numeric columns).
        y: the stars.
        k: the number of folds.
        seed: the fold shuffle seed.
        models: name -> pipeline; None builds the five from X's columns.
    """
    k = _n_folds(y, k)
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    if models is None:
        models = build_models(seed, [c for c in X.columns if c != "text"])
    results = {}
    for name, model in models.items():
        try:
            pred = cross_val_predict(model, X, y, cv=cv)
            results[name] = {**score(y, pred), "folds": k}
        except Exception as e:  # e.g. singular covariance on tiny data
            results[name] = {"error": type(e).__name__ + ": " + str(e)}
    return results


def majority_class_baseline(y) -> float:
    """Return the accuracy of always predicting the most common class.

    That is the largest class's share of the data: the bar every model
    must clear.
    """
    return y.value_counts().max() / len(y)


def feature_importance(X, y, seed: int = 0, sentiment_words=None):
    """Return random-forest feature importances, most important first."""
    numeric_cols = [c for c in X.columns if c != "text"]
    model = build_models(seed, numeric_cols, sentiment_words)["Random Forest"]
    model.fit(X, y)
    names = ["sentiment", *numeric_cols]
    rf = model[-1]
    pairs = zip(names, rf.feature_importances_, strict=True)
    return sorted(pairs, key=lambda t: -t[1])


def _print_report(results, importances, baseline, title):
    """Print each model's scores next to the baseline."""
    print(f"\n=== {title} ===")
    print(f"majority-class baseline: {baseline:.3f}")
    print(f"{'model':28} {'acc':>6} {'mse':>7} {'macroF1':>8} {'vs base':>8}")
    for name, r in results.items():
        if "error" in r:
            print(f"{name:28} {'(skipped: ' + r['error'][:28] + ')'}")
        else:
            lift = r["accuracy"] - baseline
            print(
                f"{name:28} {r['accuracy']:6.3f} {r['mse']:7.3f} "
                f"{r['macro_f1']:8.3f} {lift:+8.3f}"
            )
    print("\nrandom-forest feature importance:")
    for feat, imp in importances:
        print(f"  {feat:20} {imp:.3f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(
            "usage: python -m yelp_rating.train reviews.jsonl "
            "[pos_words.txt neg_words.txt]"
        )
    reviews = features.load_reviews(sys.argv[1])
    sentiment_words = None
    if len(sys.argv) >= 4:
        sentiment_words = features.load_wordlist(
            sys.argv[2]
        ) | features.load_wordlist(sys.argv[3])

    for full, label in [
        (False, "Text features only"),
        (True, "With user/business statistics"),
    ]:
        X, y, numeric_cols = features.build_frame(reviews, full=full)
        models = build_models(0, numeric_cols, sentiment_words)
        results = evaluate(X, y, models=models)
        importances = feature_importance(X, y, sentiment_words=sentiment_words)
        baseline = majority_class_baseline(y)
        _print_report(
            results,
            importances,
            baseline,
            f"{label}  ({len(reviews)} reviews, features: "
            f"{['sentiment', *numeric_cols]})",
        )
    # reporting only: the lexicon a model trained on every review would use
    lexicon = features.SentimentScore(sentiment_words).fit(X["text"]).lexicon_
    print(
        f"\nSentiment lexicon kept {len(lexicon)} terms (above-mean TF-IDF)."
    )
