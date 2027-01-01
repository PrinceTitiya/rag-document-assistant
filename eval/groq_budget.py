"""
Keep evaluation runs inside Groq's free-plan limits.

- Every reply is saved in llm_cache.json, so the same prompt is never paid for twice.
- After each real call it waits long enough to stay under tokens per minute.
- When a daily limit is reached it stops the run at once.
"""

import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

from groq import RateLimitError

CACHE_PATH = Path(__file__).parent / "llm_cache.json"
TOKENS_PER_MINUTE = 8000  # free plan, openai/gpt-oss-120b


class DailyLimitReached(BaseException):
    """
    BaseException on purpose: QueryExpander catches Exception and carries on
    without expansion, which would hide this and spoil the results.
    """


class CachedLLM:
    """Wraps a chat model; offers the same invoke(prompt).content."""

    def __init__(self, llm, model_name, path=CACHE_PATH, sleep=time.sleep):
        self.llm = llm
        self.model_name = model_name
        self.path = Path(path)
        self.sleep = sleep
        self.cache = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.requests = 0
        self.cache_hits = 0
        self._wait = 0.0
        self._last_call = 0.0

    def _key(self, prompt):
        return hashlib.sha256(f"{self.model_name}\n{prompt}".encode()).hexdigest()

    def has(self, prompt):
        return self._key(prompt) in self.cache

    def invoke(self, prompt):
        key = self._key(prompt)
        if key in self.cache:
            self.cache_hits += 1
            return SimpleNamespace(content=self.cache[key])

        remaining = self._wait - (time.monotonic() - self._last_call)
        if remaining > 0:
            self.sleep(remaining)

        try:
            response = self.llm.invoke(prompt)
        except RateLimitError as e:
            if "per day" in str(e):
                raise DailyLimitReached(str(e)) from e
            raise  # per-minute limit: the pipeline's own retry handles it

        self.requests += 1
        usage = getattr(response, "usage_metadata", None) or {}
        # Without a count, assume a large call. 15% margin on top.
        tokens = usage.get("total_tokens", 3000)
        self._wait = tokens / TOKENS_PER_MINUTE * 60 * 1.15
        self._last_call = time.monotonic()

        if response.content:
            self.cache[key] = response.content
            self.path.write_text(json.dumps(self.cache, indent=1))
        return response
