"""Aspect extraction evaluation against labeled reviews.

    python -m yelp_rating.eval_aspects labels.jsonl
    python -m yelp_rating.eval_aspects labels.jsonl --fake

- Topic precision, recall and F1, per topic and overall.
- Sentiment accuracy, on topics both the labels and the system found.
- LLM only: first-try problems, findings dropped after the repair,
  reviews needing repair or ending in error, tokens this run.
- --fake: keyword baseline only, no API key.
- Skipped labels are left out; LLM answers are cached in
  results/aspects_cache.jsonl.
- this_run: model calls made vs. answers served from the cache, plus
  cache lines skipped on load.
"""

from __future__ import annotations

import argparse
import json
import os

from yelp_rating.aspects import TOPICS, extract, keyword_aspects
from yelp_rating.label_aspects import load_labels
from yelp_rating.llm import DEFAULT_MODEL, ClaudeClient, DiskCache


def score(gold_rows: list[dict], predicted: list[list[dict]]) -> dict:
    """Compare predicted findings with the gold labels.

    Returns:
        precision, recall and F1 per topic and overall, plus sentiment
        accuracy on topics found by both.
    """
    tp = {t: 0 for t in TOPICS}
    fp, fn = dict(tp), dict(tp)
    sent_ok = sent_n = 0
    for row, pred in zip(gold_rows, predicted, strict=True):
        gold = row["labels"]
        got = {a["topic"]: a["sentiment"] for a in pred}
        for t in TOPICS:
            if t in gold and t in got:
                tp[t] += 1
                sent_n += 1
                sent_ok += gold[t] == got[t]
            elif t in got:
                fp[t] += 1
            elif t in gold:
                fn[t] += 1

    def prf(a, b, c):
        p = a / (a + b) if a + b else None
        r = a / (a + c) if a + c else None
        f = (
            2 * p * r / (p + r)
            if p and r
            else (0.0 if p is not None and r is not None else None)
        )
        return {
            "precision": _r(p),
            "recall": _r(r),
            "f1": _r(f),
            "support": a + c,
        }

    per_topic = {t: prf(tp[t], fp[t], fn[t]) for t in TOPICS}
    overall = prf(sum(tp.values()), sum(fp.values()), sum(fn.values()))
    return {
        "overall": overall,
        "per_topic": per_topic,
        "sentiment_accuracy": _r(sent_ok / sent_n if sent_n else None),
        "sentiment_pairs": sent_n,
    }


def _r(x):
    """Round to 3 places, keeping None as None."""
    return None if x is None else round(x, 3)


def run(
    labels_path,
    fake=False,
    model=None,
    cache_path="results/aspects_cache.jsonl",
    llm=None,
):
    """Score the keyword baseline and (unless fake) the LLM on the labels."""
    rows = [
        r for r in load_labels(labels_path).values() if not r.get("skipped")
    ]
    out = {
        "labeled_reviews": len(rows),
        "keyword_baseline": score(
            rows, [keyword_aspects(r["text"]) for r in rows]
        ),
    }
    if fake and llm is None:
        return out
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    llm = llm or ClaudeClient(model=model)
    label = model or DEFAULT_MODEL
    cache = DiskCache(cache_path)
    results = [extract(r["text"], llm, cache, model=label) for r in rows]
    found = sum(len(x["aspects"]) for x in results)
    out["llm"] = {
        "model": label,
        **score(rows, [x["aspects"] for x in results]),
        "findings_kept": found,
        "first_try_problems": sum(x["first_try_problems"] for x in results),
        "dropped_after_repair": sum(x["dropped"] for x in results),
        "reviews_needing_repair": sum(x["attempts"] > 1 for x in results),
        "reviews_with_errors": sum(bool(x["error"]) for x in results),
        "this_run": {
            "model_calls": sum(
                x["attempts"] for x in results if not x["cached"]
            ),
            "cache_hits": sum(x["cached"] for x in results),
            "cache_lines_skipped_on_load": cache.skipped_lines,
        },
    }
    usage = getattr(llm, "usage", None)
    if usage is not None and usage.calls:
        out["llm"]["tokens_this_run"] = {
            "input": usage.input_tokens,
            "output": usage.output_tokens,
            "calls": usage.calls,
        }
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--model", default=None)
    a = ap.parse_args()
    res = run(a.labels, a.fake, a.model)
    os.makedirs("results", exist_ok=True)
    name = (
        "results/aspects_eval_baseline.json"
        if a.fake
        else "results/aspects_eval.json"
    )
    with open(name, "w") as f:
        json.dump(res, f, indent=2)
    print(
        json.dumps(
            {
                k: (
                    v["overall"]
                    | {"sentiment_accuracy": v["sentiment_accuracy"]}
                )
                if isinstance(v, dict) and "overall" in v
                else v
                for k, v in res.items()
            },
            indent=2,
        )
    )
    print(f"saved {name}")
