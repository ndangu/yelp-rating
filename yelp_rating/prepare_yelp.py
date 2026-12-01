"""Yelp review, business, and user data preparation.

    python -m yelp_rating.prepare_yelp <folder> reviews.jsonl
    python -m yelp_rating.prepare_yelp <folder> reviews.jsonl --limit 53845 \
        --state CA

1. Businesses: keep restaurants (optionally one state).
2. Reviews: reservoir-sample --limit reviews of those businesses, uniform
   and in one pass, so the review file never sits in memory.
3. Second pass over the reviews: star sums and counts for the sampled
   users and businesses -> leave-one-out averages.
4. Users: load only the sampled reviewers (elite, review count, fans).
5. Write the joined rows under the field names features.py expects.

- Leave-one-out averages exclude the target review's rating to avoid
  direct target leakage through user and business aggregates.
- No remaining reviews -> 0.0 (no rating history).
- An unreadable line (a truncated download) is skipped, counted and
  reported at the end instead of crashing the run.
- Why: the 2022 class file is gone; this recreates its shape.
- --seed fixes the sample.
- Limit: averages still use the other reviews from any date, including
  later ones; a time-based split would need review dates.
- Limit: the Open Dataset covers other metro areas -> report results as
  this data's, not the 2022 class dataset's.
- The output holds review text -> it stays out of git (Yelp's terms).

Reference:
    https://www.yelp.com/dataset
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict


# ----------------------------------------------------------------------
# JSONL INPUT
# ----------------------------------------------------------------------


def _stream(path, skipped=None):
    """Yield one parsed JSON object per non-empty line of a file.

    Skip malformed JSON lines, including truncated records. Increment
    skipped[path] when a counter is provided.
    """
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                if skipped is not None:
                    skipped[path] += 1


# ----------------------------------------------------------------------
# LEAVE-ONE-OUT AGGREGATES
# ----------------------------------------------------------------------


def leave_one_out(total: float, count: int, own: float) -> float:
    """Average of the other ratings: (total - own) / (count - 1).

    Returns 0.0 when there is no other rating.
    """
    if count <= 1:
        return 0.0
    return round((total - own) / (count - 1), 3)


# ----------------------------------------------------------------------
# REVIEW DATASET ASSEMBLY
# ----------------------------------------------------------------------


def build(folder, out, limit=53845, state=None, seed=0):
    """Join reviews with their users and businesses and write a sample.

    Args:
        folder: where the three Yelp files are.
        out: the JSON-lines file to write.
        limit: how many reviews to keep.
        state: keep only businesses in this state; None for all.
        seed: the sampling seed.
    """
    biz_path = os.path.join(folder, "yelp_academic_dataset_business.json")
    rev_path = os.path.join(folder, "yelp_academic_dataset_review.json")
    user_path = os.path.join(folder, "yelp_academic_dataset_user.json")

    # 1) restaurant businesses, optionally one state
    businesses = set()
    skipped = defaultdict(int)
    for b in _stream(biz_path, skipped):
        cats = b.get("categories") or ""
        if "Restaurants" not in cats:
            continue
        if state and b.get("state") != state:
            continue
        businesses.add(b["business_id"])
    print(f"restaurants kept: {len(businesses)}")

    # 2) reservoir-sample `limit` reviews of those businesses (uniform, one
    # pass)
    rng = random.Random(seed)
    sample, seen = [], 0
    for r in _stream(rev_path, skipped):
        if r["business_id"] not in businesses:
            continue
        seen += 1
        if len(sample) < limit:
            sample.append(r)
        else:
            j = rng.randrange(seen)
            if j < limit:
                sample[j] = r
    print(f"matching reviews seen: {seen}, sampled: {len(sample)}")

    # 3) star sums and counts for the sampled users and businesses, over
    # every review they have (a user's other reviews can be anywhere)
    needed_users = {r["user_id"] for r in sample}
    needed_biz = {r["business_id"] for r in sample}
    user_sum, user_n = defaultdict(float), defaultdict(int)
    biz_sum, biz_n = defaultdict(float), defaultdict(int)
    for r in _stream(rev_path):  # counted once, in the first pass
        if r["user_id"] in needed_users:
            user_sum[r["user_id"]] += r["stars"]
            user_n[r["user_id"]] += 1
        if r["business_id"] in needed_biz:
            biz_sum[r["business_id"]] += r["stars"]
            biz_n[r["business_id"]] += 1

    # 4) pull only the users we need from the (large) user file
    users = {}
    for u in _stream(user_path, skipped):
        if u["user_id"] in needed_users:
            users[u["user_id"]] = u

    # 5) write the joined rows in the field names the pipeline expects
    with open(out, "w", encoding="utf-8") as f:
        for r in sample:
            u = users.get(r["user_id"], {})
            uid, bid, star = r["user_id"], r["business_id"], r["stars"]
            f.write(
                json.dumps(
                    {
                        "review_id": r.get("review_id", ""),
                        "review": r.get("text", ""),
                        "star": int(star),
                        "useful": r.get("useful", 0),
                        "cool": r.get("cool", 0),
                        "funny": r.get("funny", 0),
                        "elite": u.get("elite", ""),
                        "user_review_count": u.get("review_count", 0),
                        "user_fans": u.get("fans", 0),
                        "users_ave_star": leave_one_out(
                            user_sum[uid], user_n[uid], star
                        ),
                        "bus_ave_star": leave_one_out(
                            biz_sum[bid], biz_n[bid], star
                        ),
                    }
                )
                + "\n"
            )
    print(f"wrote {len(sample)} rows to {out}")
    for path, n in skipped.items():
        print(
            f"WARNING: skipped {n} unreadable line(s) in "
            f"{os.path.basename(path)} -> the file is likely truncated; "
            "extract or download it again"
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=53845)
    ap.add_argument("--state", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    build(a.folder, a.out, a.limit, a.state, a.seed)
