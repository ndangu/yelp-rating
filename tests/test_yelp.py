"""Classical features, ordinal metrics, and data preparation tests.

- TF-IDF math on tiny corpora: TF sums to 1, a rarer term gets a
  higher IDF.
- Lexicon cutoff: the mean-weight cutoff is recomputed by hand -> the
  test fails if the code's cut is wrong.
- Synthetic sample end to end: the best model must beat 0.30 (chance is
  0.20 for 5 classes), and every improved model trains.
- prepare_yelp: a fake three-file dataset checks the join and the
  restaurant filter.
"""

import math

from yelp_rating import features, tfidf, train


# ----------------------------------------------------------------------
# TF-IDF FROM SCRATCH
# ----------------------------------------------------------------------


def test_tokenize_drops_stopwords_and_punctuation():
    assert tfidf.tokenize("The FOOD was great, great!") == [
        "food",
        "great",
        "great",
    ]


def test_term_frequencies_sum_to_one():
    tf = tfidf.term_frequencies(["a", "a", "b", "c"])
    assert math.isclose(sum(tf.values()), 1.0)
    assert math.isclose(tf["a"], 0.5)


def test_idf_rarer_term_scores_higher():
    # "rare" in 1 of 4 docs; "common" in all 4 -> rare must weigh more
    docs = [["common", "rare"], ["common"], ["common"], ["common"]]
    idf = tfidf.inverse_document_frequencies(docs)
    assert idf["rare"] > idf["common"]
    assert math.isclose(idf["common"], 1.0)  # 1 + log(4/4) = 1


def test_lexicon_keeps_above_mean_terms_only():
    docs_tokens = [["great", "food"], ["great"], ["bland", "food"], ["ok"]]
    docs_tfidf = tfidf.build_tfidf(docs_tokens)
    lex = tfidf.select_sentiment_lexicon(
        docs_tfidf, {"great", "bland", "ok", "food"}
    )
    assert lex  # nonempty vocabulary
    # recompute each word's mean weight by hand, then the cutoff
    words = {"great", "bland", "ok", "food"}
    means = {}
    for w in words:
        weights = [doc[w] for doc in docs_tfidf if w in doc]
        means[w] = sum(weights) / len(weights)
    cutoff = sum(means.values()) / len(means)
    assert set(lex) == {w for w, m in means.items() if m >= cutoff}
    assert set(lex) < words  # verify the cutoff removes at least one term


def test_sentiment_score_averages_lexicon_weights():
    lex = {"great": 2.0, "good": 1.0}
    assert tfidf.sentiment_score(["great", "good", "food"], lex) == 1.5
    assert tfidf.sentiment_score(["food"], lex) == 0.0  # empty candidate sentiment vocabulary


# ----------------------------------------------------------------------
# FEATURE ASSEMBLY
# ----------------------------------------------------------------------


def test_parse_elite_counts_years():
    assert features.parse_elite("2015,2016,2017") == 3
    assert features.parse_elite("") == 0
    assert features.parse_elite("None") == 0
    assert features.parse_elite(2) == 2


def test_assemble_shapes_and_reaction_sum():
    reviews = [
        {
            "review": "great food",
            "star": 5,
            "useful": 2,
            "cool": 1,
            "funny": 1,
            "users_ave_star": 4.5,
            "bus_ave_star": 4.0,
            "user_review_count": 10,
            "user_fans": 3,
            "elite": "2016",
        },
        {
            "review": "terrible slow",
            "star": 1,
            "useful": 0,
            "cool": 0,
            "funny": 0,
            "users_ave_star": 1.5,
            "bus_ave_star": 2.0,
            "user_review_count": 2,
            "user_fans": 0,
            "elite": "",
        },
    ]
    X, y, names = features.build_frame(reviews, full=True)
    assert len(X) == 2 and list(y) == [5, 1]
    assert X.iloc[0]["reactions"] == 4.0  # 2 + 1 + 1
    assert list(X["text"]) == ["great food", "terrible slow"]
    assert set(features.STAT_FEATURES).issubset(set(names))
    assert "text" not in names and "sentiment" not in names
    # text-only drops the stat features
    X2, _, names2 = features.build_frame(reviews, full=False)
    assert not set(features.STAT_FEATURES).intersection(set(names2))


def test_sentiment_lexicon_comes_from_training_reviews_only():
    train_texts = ["great great food", "awful service", "great service"]
    scorer = features.SentimentScore().fit(train_texts)
    # a word seen only at test time cannot be in the lexicon
    assert "delicious" not in scorer.lexicon_
    scores = scorer.transform(["delicious delicious", "great food"])
    assert scores.shape == (2, 1)
    assert scores[0, 0] == 0.0  # no training lexicon terms occur in this review
    assert scores[1, 0] > 0.0


def test_cross_validation_refits_the_lexicon_per_fold():
    # each fold's fitted lexicon must match one fit on that fold alone
    from sklearn.model_selection import StratifiedKFold

    reviews = features.load_reviews("data/sample_reviews.jsonl")
    X, y, cols = features.build_frame(reviews, full=False)
    tr, _ = next(
        StratifiedKFold(n_splits=3, shuffle=True, random_state=0).split(X, y)
    )
    model = train.build_models(0, cols)["Logistic Regression (L2)"]
    model.fit(X.iloc[tr], y.iloc[tr])
    fitted = model[0].named_transformers_["sentiment"].lexicon_
    alone = features.SentimentScore().fit(X["text"].iloc[tr]).lexicon_
    whole = features.SentimentScore().fit(X["text"]).lexicon_
    assert fitted == alone
    assert fitted != whole


# ----------------------------------------------------------------------
# END-TO-END
# ----------------------------------------------------------------------


def test_end_to_end_on_sample_learns_signal():
    reviews = features.load_reviews("data/sample_reviews.jsonl")
    assert len(reviews) >= 100
    X, y, names = features.build_frame(reviews, full=True)
    results = train.evaluate(X, y, k=5)
    acc = {k: v for k, v in results.items() if "accuracy" in v}
    assert acc, "at least one model should train"
    # planted signal -> best model must beat the 20% random-choice rate for 5
    # classes
    assert max(v["accuracy"] for v in acc.values()) > 0.30


# ----------------------------------------------------------------------
# ORDINAL METRICS, IMPROVED MODELS, DATA PREP
# ----------------------------------------------------------------------

import json

from yelp_rating import improved, prepare_yelp


def test_score_ordinal_metrics():
    r = train.score([5, 4, 1, 3], [5, 3, 3, 3])
    assert r["accuracy"] == 0.5
    assert r["mae"] == (0 + 1 + 2 + 0) / 4
    assert r["within_one"] == 0.75  # only the 1-vs-3 miss is >1 star off


def test_rounded_ridge_clips_to_star_range():
    import numpy as np

    m = improved.RoundedRidge().fit(
        np.array([[0.0], [1.0], [2.0]]), np.array([1, 3, 5])
    )
    preds = m.predict(np.array([[-10.0], [1.0], [10.0]]))
    assert list(preds) == [1, 3, 5]


def test_improved_models_all_train_on_sample():
    reviews = features.load_reviews("data/sample_reviews.jsonl")
    original, upgraded, baseline = improved.compare(reviews, k=3)
    assert all("accuracy" in r for r in upgraded.values()), upgraded
    assert 0 < baseline < 1


def test_prepare_yelp_joins_fields(tmp_path):
    def dump(name, rows):
        with open(tmp_path / f"yelp_academic_dataset_{name}.json", "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")

    dump(
        "business",
        [
            {
                "business_id": "b1",
                "stars": 4.5,
                "state": "CA",
                "categories": "Restaurants, Thai",
            },
            {
                "business_id": "b2",
                "stars": 3.0,
                "state": "CA",
                "categories": "Hair Salons",
            },
        ],
    )
    dump(
        "review",
        [
            {
                "business_id": "b1",
                "user_id": "u1",
                "stars": 5,
                "text": "great",
                "useful": 1,
                "cool": 0,
                "funny": 2,
            },
            {
                "business_id": "b2",
                "user_id": "u1",
                "stars": 1,
                "text": "skip me",
            },
            {
                "business_id": "b1",
                "user_id": "u2",
                "stars": 3,
                "text": "fine",
            },
        ],
    )
    dump(
        "user",
        [
            {
                "user_id": "u1",
                "review_count": 12,
                "fans": 3,
                "average_stars": 4.1,
                "elite": "2019,2020",
            }
        ],
    )
    out = tmp_path / "out.jsonl"
    prepare_yelp.build(str(tmp_path), str(out), limit=10)
    rows = [json.loads(line) for line in open(out)]
    assert len(rows) == 2  # the salon review is filtered out
    by_star = {row["star"]: row for row in rows}
    row = by_star[5]
    assert features.parse_elite(row["elite"]) == 2
    # averages leave the row's own star out (Yelp's 4.1 and 4.5 include it):
    # u1's other review is the 1-star salon; b1's other review is u2's 3
    assert row["users_ave_star"] == 1.0
    assert row["bus_ave_star"] == 3.0
    # u2 has no other review -> 0.0 ("no history"); b1's other review is 5
    assert by_star[3]["users_ave_star"] == 0.0
    assert by_star[3]["bus_ave_star"] == 5.0


def test_prepare_yelp_skips_and_reports_a_cut_off_line(tmp_path, capsys):
    def dump(name, lines):
        with open(tmp_path / f"yelp_academic_dataset_{name}.json", "w") as f:
            f.write("\n".join(lines) + "\n")

    dump(
        "business",
        ['{"business_id": "b1", "stars": 4, "categories": "Restaurants"}'],
    )
    dump(
        "review",
        ['{"business_id": "b1", "user_id": "u1", "stars": 4, "text": "ok"}'],
    )
    # a truncated download: the last user line stops mid-string
    dump("user", ['{"user_id": "u1", "fans": 2}', '{"user_id": "u2", "na'])
    out = tmp_path / "out.jsonl"
    prepare_yelp.build(str(tmp_path), str(out), limit=10)
    rows = [json.loads(line) for line in open(out)]
    assert len(rows) == 1 and rows[0]["user_fans"] == 2
    assert "skipped 1 unreadable line(s) in yelp_academic_dataset_user.json" in (
        capsys.readouterr().out
    )


def test_leave_one_out_average():
    assert prepare_yelp.leave_one_out(12.0, 3, 4) == 4.0  # (12 - 4) / 2
    assert prepare_yelp.leave_one_out(5.0, 1, 5) == 0.0  # no other rating
