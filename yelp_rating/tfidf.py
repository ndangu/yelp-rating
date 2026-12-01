"""TF-IDF weighting and sentiment lexicon construction.

1. tokenize: lowercase, letters only, drop stopwords and 1-letter tokens.
2. TF per document (count / length); IDF across the corpus, smoothed as
   1 + log(N / df) -> a term in every document weighs 1, not 0.
3. select_sentiment_lexicon: keep the words whose mean TF-IDF (over the
   documents containing them) is >= the mean over all candidates
   -> fewer, stronger features, less variance.
4. sentiment_score: mean lexicon weight of the words a review contains;
   a mean, not a sum -> the score does not grow with review length.

- No library vectorizer: the 2022 team project's choice, kept so every
  weight can be explained.
- STOPWORDS mirrors that project's "unnecessary words" list.
"""

from __future__ import annotations

import math
import re
from collections import Counter


# a small, explicit stopword list (pronouns, determiners, conjunctions,
# prepositions) mirroring the original project's "unnecessary words".
STOPWORDS = {
    "a",
    "an",
    "the",
    "this",
    "that",
    "these",
    "those",
    "i",
    "you",
    "he",
    "she",
    "it",
    "we",
    "they",
    "me",
    "him",
    "her",
    "us",
    "them",
    "my",
    "your",
    "his",
    "its",
    "our",
    "their",
    "and",
    "or",
    "but",
    "nor",
    "so",
    "yet",
    "for",
    "to",
    "of",
    "in",
    "on",
    "at",
    "by",
    "with",
    "from",
    "as",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "do",
    "does",
    "did",
    "have",
    "has",
    "had",
}

_TOKEN_RE = re.compile(r"[a-z]+")


# ----------------------------------------------------------------------
# TOKENIZATION
# ----------------------------------------------------------------------


def tokenize(text: str) -> list[str]:
    """Lowercase, strip punctuation, drop stopwords and 1-letter tokens."""
    return [
        t
        for t in _TOKEN_RE.findall((text or "").lower())
        if t not in STOPWORDS and len(t) > 1
    ]


# ----------------------------------------------------------------------
# TERM WEIGHTING
# ----------------------------------------------------------------------


def term_frequencies(tokens: list[str]) -> dict[str, float]:
    """TF: a term's count in a document divided by the document length."""
    if not tokens:
        return {}
    counts = Counter(tokens)
    n = len(tokens)
    return {term: c / n for term, c in counts.items()}


def inverse_document_frequencies(
    docs_tokens: list[list[str]],
) -> dict[str, float]:
    """IDF: log(N / number of documents containing the term).

    A smoothed variant (1 + log(N / df)) keeps weights positive so a term that
    appears everywhere still contributes a small, non-negative amount.
    """
    n_docs = len(docs_tokens)
    df: Counter[str] = Counter()
    for tokens in docs_tokens:
        for term in set(tokens):
            df[term] += 1
    return {term: 1.0 + math.log(n_docs / d) for term, d in df.items()}


def build_tfidf(docs_tokens: list[list[str]]) -> list[dict[str, float]]:
    """Per-document TF-IDF weight maps for a tokenized corpus."""
    idf = inverse_document_frequencies(docs_tokens)
    out = []
    for tokens in docs_tokens:
        tf = term_frequencies(tokens)
        out.append({term: tf_val * idf[term] for term, tf_val in tf.items()})
    return out


# ----------------------------------------------------------------------
# SENTIMENT LEXICON AND SCORING
# ----------------------------------------------------------------------


def select_sentiment_lexicon(
    docs_tfidf: list[dict[str, float]],
    sentiment_words: set[str],
) -> dict[str, float]:
    """Keep the sentiment words with above-average weight.

    A word is kept if its mean TF-IDF (over the documents that contain it)
    is at or above the mean across all sentiment words: the original
    project's cut, a feature selection that reduces variance.

    Returns:
        {word: its mean TF-IDF weight} for the kept words.
    """
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for doc in docs_tfidf:
        for term, w in doc.items():
            if term in sentiment_words:
                sums[term] = sums.get(term, 0.0) + w
                counts[term] = counts.get(term, 0) + 1
    means = {t: sums[t] / counts[t] for t in sums}
    if not means:
        return {}
    cutoff = sum(means.values()) / len(means)
    return {t: m for t, m in means.items() if m >= cutoff}


def sentiment_score(tokens: list[str], lexicon: dict[str, float]) -> float:
    """Mean lexicon weight of the sentiment words present in a review.

    Averaging (rather than summing) keeps the feature length-independent, the
    overfitting guard the original project chose.
    """
    weights = [lexicon[t] for t in tokens if t in lexicon]
    return sum(weights) / len(weights) if weights else 0.0
