import unittest

from eval.metrics import hit_at_k, mrr

A, B, C = ("a.pdf", 1), ("a.pdf", 2), ("b.pdf", 1)

ROWS = [
    ([A, B, C], {A}),   # correct page first
    ([B, C, A], {A}),   # correct page third
    ([B, C], {A}),      # correct page missing
    ([C, B, B], {B}),   # repeated page: the first position counts
]


class MetricTests(unittest.TestCase):
    def test_hit_at_k(self):
        self.assertAlmostEqual(hit_at_k(ROWS, k=5), 3 / 4)
        self.assertAlmostEqual(hit_at_k(ROWS, k=1), 1 / 4)

    def test_mrr(self):
        self.assertAlmostEqual(mrr(ROWS), (1 + 1 / 3 + 0 + 1 / 2) / 4)

    def test_same_page_number_in_another_pdf_is_wrong(self):
        self.assertEqual(hit_at_k([([C], {A})]), 0)
        self.assertEqual(mrr([([C], {A})]), 0)


if __name__ == "__main__":
    unittest.main()
