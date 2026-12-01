"""Review loading and fold-local classical feature construction.

- Input: JSON lines, one review per line; fields are matched
  case-insensitively and under aliases (star/stars, review/text, ...).
- build_frame(full=False): review text + reactions and elite years.
- build_frame(full=True): adds user and business average stars, the
  user's review count and fans (the original "with vs. without
  statistics" comparison).
- SentimentScore: a scikit-learn transformer -> IDF and the lexicon are
  learned in fit, so inside a pipeline only the training fold shapes
  them (no test-fold leakage).
- engineered(): sentiment + the per-row columns, ready for a pipeline.
- reactions: useful + cool + funny as one feature; the 2022 project
  found combining them raised accuracy by about 3%.
- sentiment_words=None -> every token is a candidate; the above-mean
  TF-IDF cut still prunes the lexicon.
- parse_elite: comma-separated years, "None", empty or a number -> count.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer

from yelp_rating import tfidf


# user/business "statistics" features (the second dataset in the original
# study).
STAT_FEATURES = [
    "user_avg_star",
    "business_avg_star",
    "user_review_count",
    "user_fans",
]


# ----------------------------------------------------------------------
# REVIEW FIELD NORMALIZATION
# ----------------------------------------------------------------------


def _get(row: dict, *names, default=0):
    """Resolve the first nonempty value across case-insensitive aliases."""
    low = {k.lower(): v for k, v in row.items()}
    for n in names:
        v = low.get(n.lower())
        if v is not None and v != "":
            return v
    return default


def load_reviews(path: str) -> list[dict]:
    """Read a JSON-lines file into review dicts, skipping blank lines."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_wordlist(path: str) -> set[str]:
    """Read a sentiment word list (one word per line)."""
    with open(path, encoding="utf-8") as f:
        return {w.strip().lower() for w in f if w.strip()}


def parse_elite(value) -> int:
    """Normalize the elite-year field to a count.

    The field arrives as a comma-separated string of years (e.g. "2015,2016"),
    sometimes the literal "None"/empty, sometimes already a number. Mirrors the
    original project's convertElite().
    """
    if value is None or value == "" or value == "None":
        return 0
    if isinstance(value, (int, float)):
        return int(value)
    return len([y for y in str(value).split(",") if y.strip()])


def _texts(X) -> list[str]:
    """Convert a Series, one-column frame, or list to review strings."""
    if isinstance(X, pd.DataFrame):
        X = X.iloc[:, 0]
    return ["" if v is None else str(v) for v in list(X)]


# ----------------------------------------------------------------------
# FOLD-LOCAL SENTIMENT FEATURES
# ----------------------------------------------------------------------


class SentimentScore(BaseEstimator, TransformerMixin):
    """Mean lexicon weight per review, with the lexicon learned in fit.

    1. fit: tokenize the training reviews, compute TF-IDF on them only,
       keep the above-mean-weight candidate words (tfidf.py).
    2. transform: score any review against that fitted lexicon.

    Cross-validation refits the lexicon within each training fold,
    preventing test reviews from influencing the fitted vocabulary.
    """

    def __init__(self, sentiment_words=None):
        """Set the candidate vocabulary; None means every token."""
        self.sentiment_words = sentiment_words

    def fit(self, X, y=None):
        """Fit TF-IDF weights and the lexicon using training reviews only."""
        docs_tokens = [tfidf.tokenize(t) for t in _texts(X)]
        vocab = (
            set(self.sentiment_words)
            if self.sentiment_words
            else {t for toks in docs_tokens for t in toks}
        )
        self.lexicon_ = tfidf.select_sentiment_lexicon(
            tfidf.build_tfidf(docs_tokens), vocab
        )
        return self

    def transform(self, X):
        """Return one fitted-lexicon sentiment score per review."""
        scores = [
            tfidf.sentiment_score(tfidf.tokenize(t), self.lexicon_)
            for t in _texts(X)
        ]
        return np.asarray(scores, dtype=float).reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        """Name the one output column."""
        return np.asarray(["sentiment"], dtype=object)


# ----------------------------------------------------------------------
# MODEL FEATURE ASSEMBLY
# ----------------------------------------------------------------------


def build_frame(reviews: list[dict], full: bool = True):
    """Build (frame, y, numeric_cols) from raw reviews.

    Args:
        reviews: the raw review dicts.
        full: True to add the user and business statistics.

    Returns:
        a frame with a "text" column plus the per-row numeric columns,
        the stars, and the numeric column names. Nothing here is fitted
        across rows, so building it before a split leaks nothing.
    """
    rows = []
    for r in reviews:
        feat = {
            "text": str(_get(r, "review", "text", default="")),
            # one reactions count: keeps the reputation signal without
            # letting the model over-weight it (the +~3% trick)
            "reactions": float(_get(r, "useful", "user_useful_count"))
            + float(_get(r, "cool", "user_cool_count"))
            + float(_get(r, "funny", "user_funny_count")),
            "elite_years": parse_elite(_get(r, "elite", default="")),
        }
        if full:
            feat["user_avg_star"] = float(
                _get(r, "users_ave_star", "user_ave_star")
            )
            feat["business_avg_star"] = float(_get(r, "bus_ave_star"))
            feat["user_review_count"] = float(_get(r, "user_review_count"))
            feat["user_fans"] = float(_get(r, "user_fans"))
        rows.append(feat)

    df = pd.DataFrame(rows)
    y = pd.Series(
        [int(_get(r, "star", "stars")) for r in reviews], name="star"
    )
    numeric_cols = [c for c in df.columns if c != "text"]
    return df, y, numeric_cols


def engineered(numeric_cols, sentiment_words=None):
    """Sentiment (fitted per fold) + the per-row columns, in that order."""
    return ColumnTransformer(
        [
            ("sentiment", SentimentScore(sentiment_words), "text"),
            ("num", "passthrough", list(numeric_cols)),
        ]
    )
