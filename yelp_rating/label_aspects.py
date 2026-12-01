"""Resumable review aspect labeling utility.

    python -m yelp_rating.label_aspects reviews.jsonl labels.jsonl --n 100

- Per topic: p positive, n negative, m mixed, Enter not mentioned;
  s skips the review, q saves and quits.
- Each review is appended to the labels file once finished -> stopping
  after 3 is fine; a rerun skips labeled ids. A review quit midway
  is not saved.
- --seed fixes which reviews come up and their order.
- Labeling is separate from scoring -> the gold set cannot be tuned to
  the system being scored.
- main takes ask and say functions -> tests drive it without a terminal.
- Labels hold review text -> labels.jsonl is gitignored.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import textwrap

from yelp_rating import features
from yelp_rating.aspects import TOPICS


KEYS = {"p": "positive", "n": "negative", "m": "mixed", "": None}


def review_id(row: dict, i: int) -> str:
    """Return a review's id, or its line number when it has none."""
    return str(row.get("review_id") or f"line-{i}")


def load_labels(path: str) -> dict:
    """Load the labels saved so far, keyed by review id."""
    out = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    out[row["id"]] = row
    return out


def pick(reviews: list[dict], n: int, seed: int = 0) -> list[tuple[str, str]]:
    """The fixed list of (id, text) to label: the same n reviews every run."""
    order = list(range(len(reviews)))
    random.Random(seed).shuffle(order)
    picked = []
    for i in order:
        text = str(
            features._get(reviews[i], "review", "text", default="")
        ).strip()
        if text:
            picked.append((review_id(reviews[i], i), text))
        if len(picked) == n:
            break
    return picked


def parse_answer(raw: str):
    """Read one keypress as an answer.

    Returns:
        ("label", the sentiment or None), ("skip", None), ("quit", None),
        or ("again", None) for anything unrecognized.
    """
    a = raw.strip().lower()
    if a == "q":
        return "quit", None
    if a == "s":
        return "skip", None
    if a in KEYS:
        return "label", KEYS[a]
    return "again", None


def main(argv=None, ask=input, say=print):
    """Run a labeling session.

    Args:
        argv: command-line arguments; None for sys.argv.
        ask: reads an answer (input, or a fake in tests).
        say: prints text (print, or a fake in tests).
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("reviews")
    ap.add_argument("labels")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    done = load_labels(a.labels)
    todo = [
        (rid, t)
        for rid, t in pick(features.load_reviews(a.reviews), a.n, a.seed)
        if rid not in done
    ]
    say(
        f"{len(done)} labeled, {len(todo)} to go. p/n/m, Enter = not "
        f"mentioned, s = skip, q = quit."
    )
    for rid, text in todo:
        say(
            "\n"
            + "-" * 70
            + f"\n[{len(done) + 1}/{len(done) + len(todo)}] {rid}\n"
        )
        say(textwrap.fill(text, 90))
        labels, skipped = {}, False
        for topic in TOPICS:
            while True:
                kind, value = parse_answer(ask(f"  {topic:12}> "))
                if kind != "again":
                    break
                say("  (p, n, m, Enter, s, or q)")
            if kind == "quit":
                say(f"Saved. {len(done)} labeled so far.")
                return done
            if kind == "skip":
                skipped = True
                break
            if value:
                labels[topic] = value
        row = {"id": rid, "text": text, "labels": labels, "skipped": skipped}
        with open(a.labels, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        done[rid] = row
    say(f"All done: {len(done)} labeled.")
    return done


if __name__ == "__main__":
    main()
