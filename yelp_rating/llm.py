"""Model transport, response validation, usage accounting, and disk cache.

- ClaudeClient: hard timeout (30 s default), max_retries=0, thinking
  off (it counts against max_tokens and cut short replies off), no
  sampling settings (current models reject temperature) -> one slow call
  cannot stall a run, and nothing retries quietly.
- Any client failure -> LLMUnavailableError; a reply that fails
  validation -> OutputError. Callers treat them differently.
- Usage: tokens and seconds recorded on every call, thread-safe -> cost
  per 1,000 reviews comes from what the API reports.
- Prices are not hard-coded (they change); pass dollars per million.
- DiskCache: append-only JSON lines keyed by a SHA-256 digest; rater
  and aspects put only validated answers -> a bad one gets a fresh try.
- put: one append under an OS file lock (msvcrt on Windows, fcntl
  elsewhere) -> threads or two runs sharing the file cannot lose or
  interleave lines; Windows O_APPEND alone seeks then writes, so two
  writers could overwrite each other.
- Load: a torn or corrupt line is skipped and counted (skipped_lines),
  not fatal; the worst case is one repeated call.
- get returns a deep copy and counts hits and misses -> a caller editing
  its result cannot change the cache.
- ask_validated: first JSON object in the reply, validated, with one
  repair round that feeds the error back.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field


if os.name == "nt":
    import msvcrt
else:
    import fcntl


DEFAULT_MODEL = os.environ.get("YELP_MODEL", "claude-haiku-5-5")


class LLMUnavailableError(RuntimeError):
    """The model timed out, errored, or is not configured."""


class OutputError(ValueError):
    """The model's output failed validation."""


@dataclass
class Usage:
    """Running totals of calls, tokens and latency, safe across threads."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: list = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, inp, out, secs):
        """Add one call's tokens and seconds."""
        with self._lock:
            self.calls += 1
            self.input_tokens += inp
            self.output_tokens += out
            self.seconds.append(secs)

    def cost(
        self, price_in: float | None, price_out: float | None
    ) -> float | None:
        """Dollars for everything so far, or None if prices weren't given."""
        if price_in is None or price_out is None:
            return None
        return (
            self.input_tokens * price_in + self.output_tokens * price_out
        ) / 1_000_000


# ----------------------------------------------------------------------
# MODEL TRANSPORT AND USAGE
# ----------------------------------------------------------------------


class ClaudeClient:
    """A thin Anthropic client with a timeout, no retries, and usage totals."""

    def __init__(self, model: str | None = None, timeout: float = 30.0):
        """Connect to the API.

        Args:
            model: model name; defaults to YELP_MODEL or a small model.
            timeout: seconds before a call gives up.

        Raises:
            LLMUnavailableError: If the client cannot be configured.
        """
        try:
            import anthropic

            self._client = anthropic.Anthropic(timeout=timeout, max_retries=0)
        except Exception as e:  # missing package or API key
            raise LLMUnavailableError(
                f"model client not configured: {e}"
            ) from e
        # newer SDKs build a client with no key and fail on every call
        if not (self._client.api_key or self._client.auth_token):
            raise LLMUnavailableError("no API key: set ANTHROPIC_API_KEY")
        self.model = model or DEFAULT_MODEL
        self.usage = Usage()
        self._tls = threading.local()

    def last_usage(self) -> tuple[int, int, float]:
        """Return (input tokens, output tokens, seconds) of the last call."""
        return getattr(self._tls, "last", (0, 0, 0.0))

    def complete(self, system: str, user: str, max_tokens: int = 300) -> str:
        """Send one prompt and return the reply's text.

        Raises:
            LLMUnavailableError: on a timeout, rate limit or network error.
        """
        t0 = time.perf_counter()
        try:
            msg = self._client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                thinking={"type": "disabled"},
                system=system,
                messages=[{"role": "user", "content": user}],
            )
        except Exception as e:
            raise LLMUnavailableError(str(e)) from e
        secs = time.perf_counter() - t0
        self._tls.last = (
            msg.usage.input_tokens,
            msg.usage.output_tokens,
            secs,
        )
        self.usage.add(msg.usage.input_tokens, msg.usage.output_tokens, secs)
        return "".join(
            b.text for b in msg.content if getattr(b, "type", "") == "text"
        )


# ----------------------------------------------------------------------
# CROSS-PROCESS APPEND LOCKING
# ----------------------------------------------------------------------


def _lock_file(fd: int, timeout: float = 10.0) -> None:
    """Take an exclusive lock on the file behind fd, waiting if held."""
    if os.name != "nt":
        fcntl.flock(fd, fcntl.LOCK_EX)
        return
    # windows locks byte ranges: everyone locks byte 0 (past the end of an
    # empty file is allowed); retry every 1 ms, not the built-in 1 s
    deadline = time.monotonic() + timeout
    while True:
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.001)


def _unlock_file(fd: int) -> None:
    """Release the lock taken by _lock_file."""
    if os.name != "nt":
        fcntl.flock(fd, fcntl.LOCK_UN)
        return
    os.lseek(fd, 0, os.SEEK_SET)
    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)


def append_line(path: str, data: bytes) -> None:
    """Append bytes to a file in one piece, even with other writers.

    O_BINARY keeps Windows from turning each newline into CRLF.
    """
    flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT
    fd = os.open(path, flags | getattr(os, "O_BINARY", 0), 0o644)
    try:
        _lock_file(fd)
        try:
            os.write(fd, data)
        finally:
            _unlock_file(fd)
    finally:
        os.close(fd)


# ----------------------------------------------------------------------
# VALIDATED RESPONSE CACHE
# ----------------------------------------------------------------------


class DiskCache:
    """A JSON-lines cache: one {"key", "value"} per line, appended.

    Attributes:
        hits: lookups answered from the cache this run.
        misses: lookups that had to call the model this run.
        skipped_lines: unreadable lines ignored when the file was loaded.
    """

    def __init__(self, path: str | None):
        """Load the cache file, if there is one.

        A line that is not a complete {"key", "value"} object (a run killed
        mid-write, or a hand edit) is skipped and counted, not fatal: the
        worst case is one repeated call.

        Args:
            path: a JSON-lines file; None uses an in-memory cache only.
        """
        self.path, self.data, self._lock = path, {}, threading.Lock()
        self.hits = self.misses = self.skipped_lines = 0
        if path and os.path.exists(path):
            with open(path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                        self.data[row["key"]] = row["value"]
                    except (json.JSONDecodeError, KeyError, TypeError):
                        self.skipped_lines += 1

    @staticmethod
    def key(*parts) -> str:
        """Hash the parts of a request into a cache key."""
        return hashlib.sha256(
            json.dumps(parts, sort_keys=True).encode()
        ).hexdigest()[:32]

    def get(self, key):
        """Return a copy of the cached answer for a key, or None.

        A copy, so a caller editing its result cannot change what the next
        lookup returns.
        """
        with self._lock:
            value = self.data.get(key)
            if value is None:
                self.misses += 1
                return None
            self.hits += 1
        return copy.deepcopy(value)

    def put(self, key, value):
        """Cache an answer and append it to the file.

        The line goes through append_line: one write under an OS file
        lock, so another process appending at the same time cannot
        overwrite or split it.
        """
        line = (json.dumps({"key": key, "value": value}) + "\n").encode()
        with self._lock:
            self.data[key] = copy.deepcopy(value)
            if self.path:
                append_line(self.path, line)


# ----------------------------------------------------------------------
# RESPONSE PARSING AND CORRECTIVE RETRY
# ----------------------------------------------------------------------


def first_json_object(text: str):
    """Return the first JSON object in the model's reply.

    Raises:
        OutputError: If there is none, or it is not valid JSON.
    """
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise OutputError("no JSON object in the reply")
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError as e:
        raise OutputError(f"invalid JSON: {e.msg}") from e


def ask_validated(
    llm, system: str, user: str, validate, max_tokens: int = 300
):
    """Call the model, validate the reply, and allow one repair round.

    Returns:
        (value, attempts).

    Raises:
        OutputError: If both attempts fail validation.
    """
    prompt = user
    for attempt in (1, 2):
        text = llm.complete(system, prompt, max_tokens=max_tokens)
        try:
            return validate(first_json_object(text)), attempt
        except OutputError as e:
            if attempt == 2:
                raise
            prompt = (
                f"{user}\n\nYour previous reply was rejected: {e}. Reply "
                f"with corrected JSON only."
            )
    raise AssertionError("unreachable")


def percentile(xs, p):
    """Return the p-th percentile of a list, or None if it's empty."""
    if not xs:
        return None
    xs = sorted(xs)
    i = min(len(xs) - 1, max(0, round(p / 100 * (len(xs) - 1))))
    return xs[i]
