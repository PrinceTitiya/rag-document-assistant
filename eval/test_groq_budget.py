import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import httpx
from groq import RateLimitError

from eval.groq_budget import CachedLLM, DailyLimitReached
from src.query_expander import QueryExpander


def limit_error(text):
    response = httpx.Response(429, request=httpx.Request("POST", "http://test"))
    return RateLimitError(text, response=response, body=None)


class FakeLLM:
    def __init__(self, error=None):
        self.calls, self.error = 0, error

    def invoke(self, prompt):
        self.calls += 1
        if self.error:
            raise self.error
        return SimpleNamespace(content="reply", usage_metadata={"total_tokens": 4000})


class CachedLLMTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "cache.json"
        self.waits = []

    def make(self, fake):
        return CachedLLM(fake, "model", path=self.path, sleep=self.waits.append)

    def test_same_prompt_is_only_sent_once_even_after_restart(self):
        fake = FakeLLM()
        self.make(fake).invoke("a")
        self.assertEqual(self.make(fake).invoke("a").content, "reply")
        self.assertEqual(fake.calls, 1)

    def test_waits_according_to_tokens_used(self):
        llm = self.make(FakeLLM())
        llm.invoke("a")
        llm.invoke("b")
        self.assertAlmostEqual(self.waits[0], 4000 / 8000 * 60 * 1.15, delta=1)

    def test_daily_limit_is_not_swallowed_by_query_expansion(self):
        llm = self.make(FakeLLM(limit_error("requests per day (RPD): Limit 100")))
        with self.assertRaises(DailyLimitReached):
            QueryExpander(llm).expand("question")

    def test_minute_limit_stays_a_normal_rate_limit_error(self):
        llm = self.make(FakeLLM(limit_error("tokens per minute (TPM)")))
        with self.assertRaises(RateLimitError):
            llm.invoke("a")


if __name__ == "__main__":
    unittest.main()
