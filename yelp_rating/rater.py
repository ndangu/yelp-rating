"""Schema-validated model rating predictions and batch execution.

- Contract: the reply must be exactly {"stars": 1-5}; a digit string is
  accepted. One repair round, then the review is a miss (stars None),
  counted, never dropped.
- Text only, cut at 4,000 chars -> cost per review stays predictable,
  and the fair comparison is the text-only classical model.
- Tokens and seconds from both attempts are stored with the result
  -> cost and latency survive cached reruns.
- cache_key: model (default llm.model), PROMPT_VERSION, system prompt,
  MAX_TOKENS, review -> changing any of them misses. No sampling
  settings are sent, so none are key parts.
- Only a valid answer is cached -> a miss gets a fresh try next run.
- secs_this_run on every result -> reports split paid calls from hits.
- rate_many: one call per distinct review, duplicates copied (two
  threads missing the same key at once would both pay); order kept.
  An outage raises; finished answers are cached, so a rerun resumes.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

from yelp_rating.llm import DiskCache, OutputError, first_json_object


PROMPT_VERSION = "rater-v1"
RATER_SYSTEM = (
    "You predict the star rating (1 to 5) that a Yelp reviewer gave, using "
    "only the review "
    "text. Reply with one JSON object and nothing else: "
    '{"stars": <integer 1-5>}.'
)
MAX_CHARS = 4000  # long reviews are truncated to keep cost predictable
MAX_TOKENS = 20  # {"stars": 5} is about 7 tokens


# ----------------------------------------------------------------------
# RATING RESPONSE VALIDATION
# ----------------------------------------------------------------------


def validate_stars(obj) -> int:
    """Return the star rating from a reply.

    Raises:
        OutputError: unless the reply is exactly {"stars": 1-5}.
    """
    if not isinstance(obj, dict) or set(obj) != {"stars"}:
        raise OutputError('reply must be exactly {"stars": <integer 1-5>}')
    v = obj["stars"]
    if isinstance(v, str) and v.strip().isdigit():
        v = int(v)
    if not isinstance(v, int) or isinstance(v, bool) or not 1 <= v <= 5:
        raise OutputError("stars must be an integer from 1 to 5")
    return v


def _usage(llm):
    """Return the last call's (input tokens, output tokens, seconds)."""
    fn = getattr(llm, "last_usage", None)
    return fn() if fn else (0, 0, 0.0)


# ----------------------------------------------------------------------
# SINGLE REVIEW AND CACHE
# ----------------------------------------------------------------------


def cache_key(text: str, model: str) -> str:
    """Return the cache key for one review: everything that sets the answer.

    The client sends no sampling settings, so none are key parts.
    """
    return DiskCache.key(
        model, PROMPT_VERSION, RATER_SYSTEM, MAX_TOKENS, text[:MAX_CHARS]
    )


def rate_one(
    text: str, llm, cache: DiskCache | None = None, model: str = ""
) -> dict:
    """Rate one review with the model (or the cache).

    Args:
        text: the review.
        llm: anything with complete(system, user, max_tokens).
        cache: where validated answers are kept; None for no cache.
        model: the model name for the key; defaults to llm.model.

    Returns:
        {"stars": 1-5 or None, "attempts", "in", "out", "secs",
        "error", "cached", "secs_this_run"}. "in", "out" and "secs" are
        the tokens and model seconds of the call that made the answer,
        even when it came from the cache; "secs_this_run" is what this
        lookup or call actually took.
    """
    t0 = time.perf_counter()
    text = (text or "")[:MAX_CHARS]
    key = cache_key(text, model or getattr(llm, "model", ""))
    if cache is not None and (hit := cache.get(key)) is not None:
        return {
            **hit,
            "cached": True,
            "secs_this_run": time.perf_counter() - t0,
        }
    prompt, used = f"Review:\n{text}", [0, 0, 0.0]
    result = {"stars": None, "attempts": 0, "error": None}
    for attempt in (1, 2):
        reply = llm.complete(RATER_SYSTEM, prompt, max_tokens=MAX_TOKENS)
        inp, out, secs = _usage(llm)
        used = [used[0] + inp, used[1] + out, used[2] + secs]
        result["attempts"] = attempt
        try:
            result["stars"] = validate_stars(first_json_object(reply))
            result["error"] = None
            break
        except OutputError as e:
            result["error"] = str(e)
            prompt = (
                f"Review:\n{text}\n\nYour previous reply was rejected: {e}. "
                'Reply with {"stars": <integer 1-5>} only.'
            )
    result.update({"in": used[0], "out": used[1], "secs": used[2]})
    if cache is not None and result["stars"] is not None:
        cache.put(key, result)  # an invalid answer gets a fresh try
    return {
        **result,
        "cached": False,
        "secs_this_run": time.perf_counter() - t0,
    }


# ----------------------------------------------------------------------
# BATCH RATING
# ----------------------------------------------------------------------


def rate_many(
    texts, llm, cache=None, model="", workers: int = 4
) -> list[dict]:
    """Rate in parallel (order preserved), one call per distinct review.

    Duplicate reviews in one batch are rated once and copied, because two
    threads missing the cache on the same key at the same moment would
    otherwise both pay. A model outage stops the run loudly; answers
    finished before it are already cached, so a re-run resumes.
    """
    texts = [(t or "")[:MAX_CHARS] for t in texts]
    unique = list(dict.fromkeys(texts))
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        rated = dict(
            zip(
                unique,
                pool.map(lambda t: rate_one(t, llm, cache, model), unique),
                strict=True,
            )
        )
    out, seen = [], set()
    for t in texts:
        if t in seen:  # answered by the first copy, no call of its own
            out.append({**rated[t], "cached": True, "secs_this_run": 0.0})
        else:
            seen.add(t)
            out.append(rated[t])
    return out
