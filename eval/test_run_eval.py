import tempfile
import unittest
from pathlib import Path

from eval.run_eval import CountingExpander, load_questions

PAGES = {"a.pdf": 10}


def load(text):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "q.csv"
        path.write_text("question,answer,pdf,page\n" + text, encoding="utf-8")
        return load_questions(path, PAGES)


class LoadQuestionsTests(unittest.TestCase):
    def test_reads_one_page_several_pages_and_unanswerable(self):
        rows = load('"What, exactly?",x,a.pdf,3\nQ2,x,a.pdf,4;5\nQ3,,,\n')
        self.assertEqual(rows[0]["question"], "What, exactly?")
        self.assertEqual(rows[0]["correct"], {("a.pdf", 3)})
        self.assertEqual(rows[1]["correct"], {("a.pdf", 4), ("a.pdf", 5)})
        self.assertEqual(rows[2]["correct"], set())

    def test_rejects_bad_rows(self):
        for bad in ("Q,x,b.pdf,1", "Q,x,a.pdf,11", "Q,x,a.pdf,0",
                    "Q,x,a.pdf,two", "Q,x,a.pdf,", ",x,a.pdf,1"):
            with self.subTest(bad), self.assertRaises(ValueError):
                load(bad + "\n")


class CountingExpanderTests(unittest.TestCase):
    def test_counts_failed_expansions(self):
        class Fake:
            def expand(self, question):
                return [] if question == "fail" else ["variant"]

        expander = CountingExpander(Fake())
        expander.expand("ok")
        expander.expand("fail")
        self.assertEqual(expander.failures, 1)


if __name__ == "__main__":
    unittest.main()
