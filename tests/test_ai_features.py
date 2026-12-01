"""Offline model rating, aspect, cache, and evaluation tests.

- Rater: bad reply shapes rejected, one repair round, usage summed,
  invalid twice -> a recorded miss, the cache makes reruns free.
- Comparison: the split is stratified, capped and disjoint; invalid
  answers count as wrong; the --fake run works end to end.
- Aspects: invented quotes, unknown topics or sentiments and duplicates
  are rejected; the repair round fixes an invented quote.
- Eval scoring, the labeling tool's save and resume, and the mismatch
  flagger ranking planted 5-star contradictions first.
- Cache: the key covers model, prompt version and system prompt;
  invalid answers are not cached; corrupt lines are skipped; two writers
  never interleave; hits return copies; duplicates and a rerun after an
  outage pay only for what's left.
"""

import json
import random
import threading
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from yelp_rating import (
    aspects,
    compare_llm,
    eval_aspects,
    label_aspects,
    mismatch,
    rater,
)
from yelp_rating import llm as llm_module
from yelp_rating.llm import DiskCache, LLMUnavailableError, OutputError


class Scripted:
    """Returns the given replies in order; records calls; reports fake usage."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), 0

    def complete(self, system, user, max_tokens=300):
        self.calls += 1
        r = self.replies.pop(0)
        return r if isinstance(r, str) else json.dumps(r)

    def last_usage(self):
        return (100, 5, 0.2)


# ----------------------------------------------------------------------
# RATER
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "obj",
    [
        {"stars": 0},
        {"stars": 6},
        {"stars": 4.5},
        {"stars": True},
        {"rating": 4},
        {"stars": 4, "why": "x"},
        [4],
    ],
)
def test_rater_rejects_bad_shapes(obj):
    with pytest.raises(OutputError):
        rater.validate_stars(obj)


def test_rater_accepts_digit_strings():
    assert rater.validate_stars({"stars": "4"}) == 4


def test_rater_repairs_once_and_sums_usage():
    llm = Scripted("I think 4 stars", {"stars": 4})
    r = rater.rate_one("good food", llm)
    assert (
        r["stars"] == 4
        and r["attempts"] == 2
        and r["in"] == 200
        and r["out"] == 10
    )


def test_rater_invalid_twice_is_a_counted_miss():
    r = rater.rate_one("text", Scripted({"stars": 9}, "nope"))
    assert r["stars"] is None and r["error"]


def test_rater_cache_makes_reruns_free(tmp_path):
    cache = DiskCache(str(tmp_path / "c.jsonl"))
    rater.rate_one("same text", Scripted({"stars": 2}), cache, model="m")
    again = Scripted()  # cache hit must bypass the model
    reloaded = DiskCache(str(tmp_path / "c.jsonl"))
    r = rater.rate_one("same text", again, reloaded, model="m")
    assert r["stars"] == 2 and r["cached"] and again.calls == 0


def test_rate_many_keeps_order():
    class Echo:
        def complete(self, s, u, max_tokens=20):
            return json.dumps({"stars": int(u.split()[-1])})

    out = rater.rate_many(
        [f"review {i}" for i in [1, 2, 3, 4, 5] * 4], Echo(), workers=4
    )
    assert [r["stars"] for r in out] == [1, 2, 3, 4, 5] * 4


# ----------------------------------------------------------------------
# CACHE
# ----------------------------------------------------------------------


class Counting:
    """Always answers {"stars": 3}; counts calls safely across threads."""

    def __init__(self, model="m", fail_after=None):
        self.model, self.calls, self.fail_after = model, 0, fail_after
        self._lock = threading.Lock()

    def complete(self, system, user, max_tokens=20):
        with self._lock:
            if self.fail_after is not None and self.calls >= self.fail_after:
                raise LLMUnavailableError("simulated outage")
            self.calls += 1
        return '{"stars": 3}'


def test_cache_key_covers_model_prompt_version_and_system_prompt(monkeypatch):
    base = rater.cache_key("text", "m")
    assert rater.cache_key("text", "m") == base
    assert rater.cache_key("text", "other-model") != base
    assert rater.cache_key("other text", "m") != base
    monkeypatch.setattr(rater, "PROMPT_VERSION", "rater-v2")
    assert rater.cache_key("text", "m") != base
    monkeypatch.undo()
    monkeypatch.setattr(rater, "RATER_SYSTEM", rater.RATER_SYSTEM + " ")
    assert rater.cache_key("text", "m") != base  # edited prompt, same version


def test_cache_key_uses_the_client_model_when_none_is_given():
    cache = DiskCache(None)
    rater.rate_one("same", Counting(model="a"), cache)
    other = Counting(model="b")
    assert not rater.rate_one("same", other, cache)["cached"]
    assert other.calls == 1


def test_invalid_answers_are_not_cached(tmp_path):
    path = tmp_path / "c.jsonl"
    cache = DiskCache(str(path))
    r = rater.rate_one("t", Scripted({"stars": 9}, "nope"), cache, model="m")
    assert r["stars"] is None and not path.exists() and not cache.data
    retry = Scripted({"stars": 4})
    assert rater.rate_one("t", retry, cache, model="m")["stars"] == 4
    assert retry.calls == 1


def test_corrupt_cache_lines_are_skipped_not_fatal(tmp_path):
    path = tmp_path / "c.jsonl"
    good = json.dumps({"key": "k1", "value": {"stars": 5}})
    path.write_text(good + "\nnot json\n" + '{"no_key": 1}\n' + '{"key": "k2", "va')
    cache = DiskCache(str(path))
    assert cache.data == {"k1": {"stars": 5}} and cache.skipped_lines == 3


def test_two_caches_appending_to_one_file_never_interleave(tmp_path):
    path = str(tmp_path / "c.jsonl")
    a, b = DiskCache(path), DiskCache(path)  # like two processes
    big = "x" * 3000  # long lines are where interleaving would show

    def write(cache, tag):
        for i in range(200):
            cache.put(f"{tag}{i}", {"text": big, "i": i})

    threads = [
        threading.Thread(target=write, args=(c, t))
        for c, t in [(a, "a"), (b, "b"), (a, "c"), (b, "d")]
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    reloaded = DiskCache(path)
    assert reloaded.skipped_lines == 0 and len(reloaded.data) == 800


def test_cache_hit_returns_a_copy():
    cache = DiskCache(None)
    rater.rate_one("t", Scripted({"stars": 2}), cache, model="m")
    first = rater.rate_one("t", Scripted(), cache, model="m")
    first["stars"] = 5
    assert rater.rate_one("t", Scripted(), cache, model="m")["stars"] == 2
    assert cache.hits == 2 and cache.misses == 1


def test_rate_many_pays_once_per_distinct_review():
    llm = Counting()
    out = rater.rate_many(["a", "b", "a", "a", "b"], llm, workers=4)
    assert llm.calls == 2 and sum(r["cached"] for r in out) == 3


def test_a_rerun_after_an_outage_only_pays_for_what_is_left(tmp_path):
    path = str(tmp_path / "c.jsonl")
    texts = [f"review {i}" for i in range(10)]
    with pytest.raises(LLMUnavailableError):
        rater.rate_many(texts, Counting(fail_after=6), DiskCache(path), workers=1)
    second = Counting()
    out = rater.rate_many(texts, second, DiskCache(path), workers=1)
    assert second.calls == 4 and sum(r["cached"] for r in out) == 6


def test_extract_caches_a_parsed_reply_but_not_an_unparsable_one():
    cache = DiskCache(None)
    good = {"topic": "food", "sentiment": "positive", "quote": "pasta was amazing"}
    aspects.extract(REVIEW, Scripted("no json", "still none"), cache, "m")
    assert not cache.data  # invalid responses remain uncached for the next run
    aspects.extract(REVIEW, Scripted({"aspects": [good]}), cache, "m")
    hit = aspects.extract(REVIEW, Scripted(), cache, "m")
    assert hit["cached"] and hit["aspects"] == [good]


def test_extract_error_from_attempt_one_does_not_outlive_a_good_repair():
    good = {"topic": "food", "sentiment": "positive", "quote": "pasta was amazing"}
    bad = {"topic": "price", "sentiment": "negative", "quote": "so pricey"}
    out = aspects.extract(REVIEW, Scripted("no json", {"aspects": [good, bad]}))
    assert out["error"] is None and out["aspects"] == [good]


def test_fake_comparison_rerun_makes_no_model_calls(tmp_path):
    path = str(tmp_path / "c.jsonl")
    name = "LLM: keyword stub (fake, not a model)"
    first = compare_llm.run("data/sample_reviews.jsonl", n=40, fake=True, cache_path=path)
    second = compare_llm.run("data/sample_reviews.jsonl", n=40, fake=True, cache_path=path)
    one, two = first["results"][name], second["results"][name]
    assert one["this_run"]["model_calls"] == 40 and one["this_run"]["cache_hits"] == 0
    assert two["this_run"]["model_calls"] == 0 and two["this_run"]["hit_rate"] == 1.0
    assert one["accuracy"] == two["accuracy"]  # cached predictions must match the cold run


# ----------------------------------------------------------------------
# COMPARISON
# ----------------------------------------------------------------------


def test_split_is_stratified_capped_and_disjoint():
    y = pd.Series([1] * 20 + [5] * 80)
    tr, te = compare_llm.split(y, 50, seed=0)
    assert len(te) == 50 and not set(tr) & set(te)
    assert sorted(y.iloc[te].value_counts().to_dict().items()) == [
        (1, 10),
        (5, 40),
    ]


def test_per_class_recall():
    assert compare_llm.per_class_recall([1, 1, 2, 2], [1, 2, 2, 2]) == {
        1: 0.5,
        2: 1.0,
    }


def test_invalid_llm_outputs_count_as_wrong():
    s = compare_llm.summarize([1, 2, 3], [1, None, 3])
    assert s["invalid_outputs"] == 1 and s["accuracy"] == pytest.approx(
        2 / 3, abs=1e-3
    )


def test_fake_comparison_runs_end_to_end():
    out = compare_llm.run("data/sample_reviews.jsonl", n=60, fake=True)
    assert out["test"] == 60 and len(out["results"]) == 4
    llm_row = out["results"]["LLM: keyword stub (fake, not a model)"]
    assert llm_row["invalid_outputs"] == 0 and llm_row["sees"] == "text"
    assert out["results"]["TF-IDF text only (logistic)"]["sees"] == "text"


# ----------------------------------------------------------------------
# ASPECTS
# ----------------------------------------------------------------------

REVIEW = "The pasta was AMAZING.  But we waited 40 minutes,\nand the server was rude!"


def test_quotes_must_really_be_in_the_review():
    ok, problems = aspects.validate_aspects(
        {
            "aspects": [
                {
                    "topic": "food",
                    "sentiment": "positive",
                    "quote": "the pasta was amazing",
                },  # case and whitespace normalization preserve the quote
                {
                    "topic": "wait",
                    "sentiment": "negative",
                    "quote": "we waited 40 minutes, and",
                },
                {
                    "topic": "price",
                    "sentiment": "negative",
                    "quote": "way too expensive",
                },  # quote absent from the review
                {
                    "topic": "music",
                    "sentiment": "positive",
                    "quote": "pasta",
                },  # unsupported aspect topic
                {
                    "topic": "food",
                    "sentiment": "positive",
                    "quote": "pasta",
                },  # duplicate aspect finding
                {
                    "topic": "service",
                    "sentiment": "angry",
                    "quote": "server was rude",
                },  # unsupported sentiment label
            ]
        },
        REVIEW,
    )
    assert [a["topic"] for a in ok] == ["food", "wait"]
    assert len(problems) == 4 and any(
        "not in the review" in p for p in problems
    )


def test_bad_shape_raises():
    with pytest.raises(OutputError):
        aspects.validate_aspects({"topics": []}, REVIEW)


def test_extract_repairs_an_invented_quote():
    llm = Scripted(
        {
            "aspects": [
                {
                    "topic": "price",
                    "sentiment": "negative",
                    "quote": "so pricey",
                }
            ]
        },
        {
            "aspects": [
                {
                    "topic": "service",
                    "sentiment": "negative",
                    "quote": "the server was rude",
                }
            ]
        },
    )
    out = aspects.extract(REVIEW, llm)
    assert (
        out["attempts"] == 2
        and out["first_try_problems"] == 1
        and out["dropped"] == 0
    )
    assert out["aspects"] == [
        {
            "topic": "service",
            "sentiment": "negative",
            "quote": "the server was rude",
        }
    ]


def test_extract_keeps_valid_findings_and_counts_drops_after_repair():
    bad = {"topic": "price", "sentiment": "negative", "quote": "so pricey"}
    good = {
        "topic": "food",
        "sentiment": "positive",
        "quote": "pasta was amazing",
    }
    out = aspects.extract(
        REVIEW, Scripted({"aspects": [good, bad]}, {"aspects": [good, bad]})
    )
    assert out["aspects"] == [good] and out["dropped"] == 1


def test_keyword_baseline():
    found = {
        a["topic"]: a["sentiment"] for a in aspects.keyword_aspects(REVIEW)
    }
    assert found == {
        "food": "positive",
        "wait": "negative",
        "service": "negative",
    }
    for a in aspects.keyword_aspects(
        REVIEW
    ):  # baseline evidence must occur in the source review
        assert aspects._norm(a["quote"]) in aspects._norm(REVIEW)


# ----------------------------------------------------------------------
# EVAL
# ----------------------------------------------------------------------


def test_score_counts_precision_recall_and_sentiment():
    gold = [
        {"labels": {"food": "positive", "wait": "negative"}},
        {"labels": {"service": "negative"}},
    ]
    pred = [
        [
            {"topic": "food", "sentiment": "positive"},
            {"topic": "price", "sentiment": "negative"},
        ],
        [{"topic": "service", "sentiment": "positive"}],
    ]
    s = eval_aspects.score(gold, pred)
    assert s["overall"] == {
        "precision": round(2 / 3, 3),
        "recall": round(2 / 3, 3),
        "f1": round(2 / 3, 3),
        "support": 3,
    }
    assert s["sentiment_accuracy"] == 0.5 and s["sentiment_pairs"] == 2


def test_eval_run_with_a_fake_model(tmp_path):
    labels = tmp_path / "labels.jsonl"
    other = "The food was not good."
    labels.write_text(
        json.dumps(
            {
                "id": "a",
                "text": REVIEW,
                "skipped": False,
                "labels": {
                    "food": "positive",
                    "wait": "negative",
                    "service": "negative",
                },
            }
        )
        + "\n"
        + json.dumps(
            {
                "id": "b",
                "text": other,
                "skipped": False,
                "labels": {"food": "negative"},
            }
        )
        + "\n"
        + json.dumps(
            {"id": "c", "text": "skip me", "skipped": True, "labels": {}}
        )
        + "\n"
    )
    llm = Scripted(
        {
            "aspects": [
                {
                    "topic": "food",
                    "sentiment": "positive",
                    "quote": "pasta was amazing",
                },
                {
                    "topic": "wait",
                    "sentiment": "negative",
                    "quote": "we waited 40 minutes",
                },
                {
                    "topic": "service",
                    "sentiment": "negative",
                    "quote": "the server was rude",
                },
            ]
        },
        {
            "aspects": [
                {
                    "topic": "food",
                    "sentiment": "negative",
                    "quote": "food was not good",
                }
            ]
        },
    )
    out = eval_aspects.run(str(labels), llm=llm, cache_path=None)
    assert out["labeled_reviews"] == 2
    assert (
        out["llm"]["overall"]["f1"] == 1.0
        and out["llm"]["sentiment_accuracy"] == 1.0
    )
    assert (
        out["keyword_baseline"]["sentiment_accuracy"] == 0.75
    )  # reads "not good" as mixed


# ----------------------------------------------------------------------
# LABELING TOOL
# ----------------------------------------------------------------------


def test_parse_answer():
    assert label_aspects.parse_answer("p") == ("label", "positive")
    assert label_aspects.parse_answer("") == ("label", None)
    assert label_aspects.parse_answer(" Q ") == ("quit", None)
    assert label_aspects.parse_answer("x") == ("again", None)


def test_labeling_saves_progress_and_resumes(tmp_path):
    reviews = tmp_path / "r.jsonl"
    reviews.write_text(
        "\n".join(
            json.dumps({"review": f"text {i}", "star": 3}) for i in range(5)
        )
    )
    labels = tmp_path / "labels.jsonl"
    answers = iter(
        [
            "p",
            "",
            "",
            "",
            "",
            "",  # review 1: food positive
            "s",  # review 2: skipped
            "n",
            "q",
        ]
    )  # review 3: quit midway (not saved)
    args = [str(reviews), str(labels), "--n", "4"]
    label_aspects.main(args, ask=lambda _: next(answers), say=lambda *_: None)
    saved = label_aspects.load_labels(str(labels))
    assert len(saved) == 2 and sum(r["skipped"] for r in saved.values()) == 1
    first = [r for r in saved.values() if not r["skipped"]][0]
    assert first["labels"] == {"food": "positive"}
    rest = iter([""] * 12)
    label_aspects.main(args, ask=lambda _: next(rest), say=lambda *_: None)
    assert (
        len(label_aspects.load_labels(str(labels))) == 4
    )  # resumed, no repeats


def test_pick_is_stable():
    rows = [{"review": f"t{i}"} for i in range(30)]
    assert label_aspects.pick(rows, 10, seed=3) == label_aspects.pick(
        rows, 10, seed=3
    )


# ----------------------------------------------------------------------
# MISMATCH
# ----------------------------------------------------------------------


def _reviews_with_planted_mismatches():
    rng = random.Random(0)
    good = [
        "amazing delicious friendly wonderful",
        "great food loved it best",
        "excellent service fresh tasty",
    ]
    bad = [
        "awful rude worst disgusting",
        "terrible slow cold bland",
        "dirty overpriced never again",
    ]
    rows = []
    for i in range(240):
        star = rng.choice([1, 2, 4, 5])
        words = (
            rng.choice(good if star >= 4 else bad)
            + " "
            + rng.choice(["place", "meal", "visit"])
        )
        rows.append({"review": words, "star": star, "review_id": f"r{i}"})
    planted = {
        "r10": "awful rude worst disgusting place",
        "r50": "terrible slow cold bland meal",
        "r90": "dirty overpriced never again visit",
    }
    for r in rows:
        if r["review_id"] in planted:  # planted contradiction: negative text with a five-star rating
            r["review"], r["star"] = planted[r["review_id"]], 5
    return rows, planted


def test_mismatch_flags_find_planted_errors_first():
    rows, planted = _reviews_with_planted_mismatches()
    flags = mismatch.flag(rows, top=5)
    assert set(planted) <= {f["id"] for f in flags[:3]}
    assert all(
        f["given_stars"] == 5 and f["text_says"] <= 2 for f in flags[:3]
    )


def test_mismatch_precision_scoring(tmp_path):
    path = tmp_path / "flags.csv"
    mismatch.write_csv(
        [
            {**{k: "" for k in mismatch.FIELDS}, "rank": i, "real": r}
            for i, r in enumerate(["y", "n", "y", ""], 1)
        ],
        str(path),
    )
    assert mismatch.score_csv(str(path)) == {
        "flagged": 4,
        "checked": 3,
        "real_mismatches": 2,
        "precision": 0.667,
    }


def test_numpy_available():
    assert np.__version__


def test_client_without_a_key_is_refused_up_front(monkeypatch):
    # newer SDKs build a keyless client and fail on every call instead
    pytest.importorskip("anthropic")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    with pytest.raises(LLMUnavailableError, match="API key"):
        llm_module.ClaudeClient()


class _FakeMessages:
    """Records the keyword arguments of messages.create."""

    def __init__(self):
        self.sent = {}

    def create(self, **kwargs):
        self.sent = kwargs
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text='{"ok": 1}')],
            usage=SimpleNamespace(input_tokens=3, output_tokens=2),
        )


def test_request_turns_thinking_off_and_sends_no_sampling_settings():
    # thinking counts against max_tokens; current models reject temperature
    import threading

    client = llm_module.ClaudeClient.__new__(llm_module.ClaudeClient)
    fake = _FakeMessages()
    client._client = SimpleNamespace(messages=fake)
    client.model, client.usage = "m", llm_module.Usage()
    client._tls = threading.local()
    assert client.complete("s", "u") == '{"ok": 1}'
    sent = fake.sent
    assert sent["thinking"] == {"type": "disabled"}
    assert not {"temperature", "top_p", "top_k"} & set(sent)
