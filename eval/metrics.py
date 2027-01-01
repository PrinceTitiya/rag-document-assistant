"""
Retrieval metrics: Hit@k and Mean Reciprocal Rank.

Both take `rows`: one (retrieved, correct) pair per question.
  retrieved : list of (pdf_name, page), best result first, e.g.
              [("a.pdf", 4), ("a.pdf", 9), ("b.pdf", 1)]
  correct   : set of (pdf_name, page) that answer the question, e.g.
              {("a.pdf", 9)}
The same page can appear more than once in `retrieved` (two chunks of one page).
`rows` only holds questions that have an answer in the PDFs, and is never empty.

Check your work:  python -m unittest eval.test_metrics
"""


def hit_at_k(rows, k=5):
    """
    Fraction of questions (0.0 to 1.0) with a correct page in the first k results.

    For one question the score is 1 (found) or 0 (not found).
    """
    return sum(bool(correct & set(retrieved[:k])) for retrieved, correct in rows) / len(rows)


def mrr(rows):
    """
    Mean Reciprocal Rank (0.0 to 1.0).

    For one question, score 1 / position of the FIRST correct result
    (positions start at 1), or 0 if none is correct. Then average.
    """
    total = 0.0
    for retrieved, correct in rows:
        for position, result in enumerate(retrieved, start=1):
            if result in correct:
                total += 1 / position
                break
    return total / len(rows)
