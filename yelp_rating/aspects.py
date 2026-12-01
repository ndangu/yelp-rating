"""Grounded review aspect extraction and keyword baseline.

- Output: {"aspects": [{topic, sentiment, quote}]}, one per topic.
- Topics: food, service, price, wait, cleanliness, ambiance. Sentiments:
  positive, negative, mixed. Anything else is rejected.
- Faithfulness guard: every quote must appear in the review word for
  word (case and spacing ignored), at most 240 chars -> the model cannot
  invent a complaint.
- validate_aspects raises OutputError only for a wrong overall shape;
  bad findings become problems and the valid ones are kept.
- extract: one repair round with the problems fed back; findings still
  invalid are dropped and counted.
- The error resets each attempt -> a first-try parse error cannot
  outlive a good repair.
- Cache key: model, PROMPT_VERSION, system prompt, MAX_TOKENS, review.
  Only a reply that parsed is cached, with its validated findings; one
  that never parsed gets a fresh try next run.
- keyword_aspects: the rule-based baseline, one sentence at a time; its
  quote is the sentence itself, so it is always real.
"""

from __future__ import annotations

import re

from yelp_rating.llm import DiskCache, OutputError, first_json_object


TOPICS = ("food", "service", "price", "wait", "cleanliness", "ambiance")
SENTIMENTS = ("positive", "negative", "mixed")
PROMPT_VERSION = "aspects-v1"
MAX_QUOTE_CHARS = 240
MAX_TOKENS = 500

ASPECT_SYSTEM = f"""You extract what a restaurant review says about each topic.
Topics (use only these): {", ".join(TOPICS)}.
  food = taste, dishes, portions; service = staff, friendliness, mistakes;
  price = cost, value; wait = waiting time, speed; cleanliness = clean or \
dirty;
  ambiance = atmosphere, noise, decor.
Sentiment: positive, negative, or mixed.
For each topic the review actually discusses, copy a short quote from the \
review that
supports it, word for word. Skip topics the review doesn't mention.
Reply with ONE JSON object and nothing else:
{{"aspects": [{{"topic": "...", "sentiment": "...", "quote": "..."}}]}}"""


# ----------------------------------------------------------------------
# QUOTE AND ASPECT VALIDATION
# ----------------------------------------------------------------------


def _norm(s: str) -> str:
    """Lowercase the text and collapse whitespace, for quote matching."""
    return re.sub(r"\s+", " ", (s or "").lower()).strip()


def validate_aspects(obj, review: str) -> tuple[list[dict], list[str]]:
    """Return (valid findings, problems).

    Raises OutputError only if the reply's overall shape is wrong; individual
    bad findings are reported as problems.
    """
    if not isinstance(obj, dict) or not isinstance(obj.get("aspects"), list):
        raise OutputError('reply must be {"aspects": [...]}')
    text = _norm(review)
    valid, problems, seen = [], [], set()
    for i, a in enumerate(obj["aspects"]):
        if not isinstance(a, dict) or set(a) != {
            "topic",
            "sentiment",
            "quote",
        }:
            problems.append(f"item {i}: needs exactly topic, sentiment, quote")
            continue
        topic, sentiment, quote = a["topic"], a["sentiment"], a["quote"]
        if topic not in TOPICS:
            problems.append(f"item {i}: unknown topic {topic!r}")
        elif sentiment not in SENTIMENTS:
            problems.append(f"item {i}: unknown sentiment {sentiment!r}")
        elif (
            not isinstance(quote, str)
            or not quote.strip()
            or len(quote) > MAX_QUOTE_CHARS
        ):
            problems.append(
                f"item {i}: quote must be 1..{MAX_QUOTE_CHARS} characters"
            )
        elif _norm(quote) not in text:
            problems.append(
                f"item {i}: quote is not in the review: {quote[:60]!r}"
            )
        elif topic in seen:
            problems.append(f"item {i}: topic {topic!r} listed twice")
        else:
            seen.add(topic)
            valid.append(
                {
                    "topic": topic,
                    "sentiment": sentiment,
                    "quote": quote.strip(),
                }
            )
    return valid, problems


# ----------------------------------------------------------------------
# VALIDATED EXTRACTION AND CACHE
# ----------------------------------------------------------------------


def cache_key(review: str, model: str) -> str:
    """Return the cache key for one review: everything that sets the answer."""
    return DiskCache.key(
        model, PROMPT_VERSION, ASPECT_SYSTEM, MAX_TOKENS, review
    )


def extract(
    review: str, llm, cache: DiskCache | None = None, model: str = ""
) -> dict:
    """LLM extraction with validation and one repair round.

    Args:
        review: the review text.
        llm: anything with complete(system, user, max_tokens).
        cache: where validated answers are kept; None for no cache.
        model: the model name for the key; defaults to llm.model.

    Returns {"aspects", "dropped", "attempts", "first_try_problems", "error",
    "cached"}.
    """
    key = cache_key(review, model or getattr(llm, "model", ""))
    if cache is not None and (hit := cache.get(key)) is not None:
        return {**hit, "cached": True}
    prompt = f"Review:\n{review}"
    out = {
        "aspects": [],
        "dropped": 0,
        "attempts": 0,
        "first_try_problems": 0,
        "error": None,
    }
    for attempt in (1, 2):
        # reset, so a first-try parse error cannot outlive a good repair
        out["attempts"], out["error"] = attempt, None
        try:
            valid, problems = validate_aspects(
                first_json_object(
                    llm.complete(ASPECT_SYSTEM, prompt, MAX_TOKENS)
                ),
                review,
            )
        except OutputError as e:
            valid, problems = [], [str(e)]
            out["error"] = str(e)
        if attempt == 1:
            out["first_try_problems"] = len(problems)
        out["aspects"], out["dropped"] = valid, len(problems)
        if not problems:
            break
        prompt = (
            f"Review:\n{review}\n\nYour previous reply had problems: "
            f"{'; '.join(problems[:5])}. "
            "Fix them. Quotes must be copied from the review word for word. "
            "Reply with JSON only."
        )
    if cache is not None and out["error"] is None:
        cache.put(key, out)  # a reply that never parsed gets a fresh try
    return {**out, "cached": False}


# ----------------------------------------------------------------------
# BASELINE KEYWORDS
# ----------------------------------------------------------------------
KEYWORDS = {
    "food": [
        "food",
        "dish",
        "dishes",
        "taste",
        "tasty",
        "flavor",
        "delicious",
        "bland",
        "pizza",
        "pasta",
        "burger",
        "sushi",
        "meal",
        "menu",
        "portion",
        "portions",
        "fresh",
    ],
    "service": [
        "service",
        "staff",
        "server",
        "waiter",
        "waitress",
        "friendly",
        "rude",
        "manager",
        "host",
        "attentive",
    ],
    "price": [
        "price",
        "prices",
        "expensive",
        "cheap",
        "overpriced",
        "value",
        "cost",
        "worth",
        "$",
    ],
    "wait": [
        "wait",
        "waited",
        "waiting",
        "slow",
        "minutes",
        "hour",
        "quick",
        "fast",
        "line",
    ],
    "cleanliness": [
        "clean",
        "dirty",
        "filthy",
        "sticky",
        "bathroom",
        "restroom",
        "gross",
    ],
    "ambiance": [
        "ambiance",
        "atmosphere",
        "decor",
        "music",
        "loud",
        "noisy",
        "cozy",
        "vibe",
        "quiet",
    ],
}
POS = {
    "amazing",
    "delicious",
    "excellent",
    "friendly",
    "great",
    "wonderful",
    "love",
    "loved",
    "best",
    "clean",
    "fresh",
    "tasty",
    "attentive",
    "cozy",
    "quick",
    "fast",
    "worth",
    "good",
    "nice",
    "cheap",
}
NEG = {
    "awful",
    "bad",
    "rude",
    "worst",
    "disappointing",
    "slow",
    "terrible",
    "overpriced",
    "dirty",
    "bland",
    "cold",
    "expensive",
    "gross",
    "filthy",
    "loud",
    "noisy",
    "sticky",
    "never",
    "not",
}


# ----------------------------------------------------------------------
# BASELINE EXTRACTOR
# ----------------------------------------------------------------------


def keyword_aspects(review: str) -> list[dict]:
    """Find topics with keywords, one sentence at a time (the baseline).

    A topic keyword marks the topic; positive or negative words in the same
    sentence set the sentiment. The quote is that sentence, so it's always
    real.
    """
    found = {}
    for sentence in re.split(r"(?<=[.!?])\s+", review or ""):
        words = re.findall(r"[a-z$]+", sentence.lower())
        for topic, kws in KEYWORDS.items():
            if topic in found or not any(k in words for k in kws):
                continue
            pos, neg = (
                sum(w in POS for w in words),
                sum(w in NEG for w in words),
            )
            sentiment = (
                "mixed" if pos and neg else "negative" if neg else "positive"
            )
            found[topic] = {
                "topic": topic,
                "sentiment": sentiment,
                "quote": sentence.strip()[:MAX_QUOTE_CHARS],
            }
    return list(found.values())
