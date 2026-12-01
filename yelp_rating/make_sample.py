"""Synthetic review dataset generation for offline evaluation.

    python -m yelp_rating.make_sample

- Not Yelp data: 200 reviews (40 per star, seed 42) built from word
  lists.
- Planted signal: more positive words at higher stars, more negative at
  lower -> models have something to learn; the accuracy means nothing.
"""

import json
import random


POS = [
    "good",
    "great",
    "delicious",
    "amazing",
    "friendly",
    "fresh",
    "wonderful",
    "excellent",
    "tasty",
    "love",
    "perfect",
    "clean",
]
NEG = [
    "bad",
    "terrible",
    "slow",
    "rude",
    "cold",
    "dirty",
    "awful",
    "disappointing",
    "bland",
    "worst",
    "overpriced",
    "greasy",
]
FILLER = [
    "the",
    "restaurant",
    "food",
    "service",
    "order",
    "table",
    "menu",
    "place",
    "meal",
    "time",
    "and",
    "was",
    "we",
    "our",
]


def make_review(star: int, rng: random.Random) -> dict:
    # more positive words at higher stars, more negative at lower
    """Make one fake review whose words lean with its star rating."""
    n_pos = {1: 0, 2: 1, 3: 2, 4: 4, 5: 6}[star] + rng.randint(0, 2)
    n_neg = {1: 6, 2: 4, 3: 2, 4: 1, 5: 0}[star] + rng.randint(0, 2)
    words = (
        rng.choices(POS, k=n_pos)
        + rng.choices(NEG, k=n_neg)
        + rng.choices(FILLER, k=8)
    )
    rng.shuffle(words)
    return {
        "review": " ".join(words),
        "star": star,
        "useful": rng.randint(0, 10),
        "cool": rng.randint(0, 6),
        "funny": rng.randint(0, 5),
        "elite": ",".join(str(2015 + i) for i in range(rng.randint(0, 3))),
        "user_review_count": rng.randint(1, 400),
        "user_fans": rng.randint(0, 50),
        "users_ave_star": round(
            min(5, max(1, star + rng.uniform(-0.8, 0.8))), 2
        ),
        "bus_ave_star": round(
            min(5, max(1, star + rng.uniform(-0.8, 0.8))), 2
        ),
    }


if __name__ == "__main__":
    rng = random.Random(42)
    rows = [make_review(star, rng) for star in range(1, 6) for _ in range(40)]
    rng.shuffle(rows)
    with open("data/sample_reviews.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} sample reviews")
