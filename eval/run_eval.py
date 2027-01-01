"""
Compare four search versions on the questions in eval/questions.csv.

    python -m eval.run_eval              # three versions, no Groq requests
    python -m eval.run_eval --expansion  # adds query expansion (1 request per new question)

See eval/README.md for the question format.
"""

import argparse
import csv
import logging
import sys
import time
from pathlib import Path

from langchain_chroma import Chroma

from eval import metrics
from eval.groq_budget import CachedLLM, DailyLimitReached
from src.config import DATA_DIR, EMBEDDING_MODEL_NAME, LLM_MODEL_NAME
from src.document_loader import DocumentLoader
from src.embedding_manager import EmbeddingManager
from src.llm import build_llm
from src.query_expander import QueryExpander
from src.retriever import RAGRetriever

EVAL_DIR = Path(__file__).parent
TOP_K = 5
FETCH_K = 20


def load_questions(path, page_counts):
    """
    Read the CSV. A row with empty `pdf` and `page` is an unanswerable question.
    `page` may list several pages separated by ';'.
    Raises ValueError naming every bad row, so typos can't skew the scores.
    """
    questions, errors = [], []

    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = {"question", "answer", "pdf", "page"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing column(s): {', '.join(sorted(missing))}")

        for row in reader:
            line = reader.line_num
            question = (row["question"] or "").strip()
            pdf = (row["pdf"] or "").strip()
            page = (row["page"] or "").strip()

            if not question:
                errors.append(f"line {line}: empty question")
                continue
            if not pdf and not page:
                questions.append({"question": question, "correct": set()})
                continue
            if pdf not in page_counts:
                errors.append(f"line {line}: unknown pdf '{pdf}'")
                continue
            try:
                pages = [int(p) for p in page.split(";")]
            except ValueError:
                errors.append(f"line {line}: page '{page}' is not a number")
                continue
            if not all(1 <= p <= page_counts[pdf] for p in pages):
                errors.append(f"line {line}: page '{page}' is outside 1-{page_counts[pdf]}")
                continue

            questions.append({"question": question, "correct": {(pdf, p) for p in pages}})

    if errors:
        raise ValueError(f"{path}:\n  " + "\n  ".join(errors))

    return questions


def to_pages(docs):
    return [(Path(d.metadata["source"]).name, d.metadata["page"]) for d in docs]


class CountingExpander:
    """
    QueryExpander returns [] when Groq fails, which would quietly turn the full
    pipeline into the previous version. Count those cases so the run can say so.
    """

    def __init__(self, expander):
        self.expander = expander
        self.failures = 0

    def expand(self, question):
        variants = self.expander.expand(question)
        if not variants:
            self.failures += 1
        return variants


def build_versions(chunks, llm):
    """Return ({name: search function}, expander or None). llm=None skips expansion."""
    print("Indexing (in memory, your app's saved index is not touched)...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=EmbeddingManager(EMBEDDING_MODEL_NAME).get_embedding_model(),
        collection_name="eval",
    )
    retriever = RAGRetriever(vectorstore, chunks, k=TOP_K, fetch_k=FETCH_K, llm=None)

    def vector_only(q):
        return retriever._dense_search(q, TOP_K)

    def hybrid(q):
        return retriever._reciprocal_rank_fusion(
            [retriever._dense_search(q, FETCH_K), retriever._bm25_search(q, FETCH_K)]
        )[:TOP_K]

    versions = {
        "Vector search only": vector_only,
        "Vector + BM25": hybrid,
        "Vector + BM25 + re-ranking": retriever.retrieve,
    }

    expander = None
    if llm:
        expander = CountingExpander(QueryExpander(llm))
        # Same models and index as above, with query expansion switched on.
        full = RAGRetriever(
            vectorstore, chunks, k=TOP_K, fetch_k=FETCH_K, use_reranker=False, llm=None
        )
        full.reranker = retriever.reranker
        full.query_expander = expander
        versions["Full pipeline with query expansion"] = full.retrieve

    return versions, expander


def score(function, rows):
    try:
        return f"{function(rows):.3f}"
    except NotImplementedError:
        return "not written"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", default=EVAL_DIR / "questions.csv")
    parser.add_argument("--expansion", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    loader = DocumentLoader(DATA_DIR)
    documents = loader.load_documents()
    page_counts = {}
    for doc in documents:
        name = Path(doc.metadata["source"]).name
        page_counts[name] = max(page_counts.get(name, 0), doc.metadata["page"])

    try:
        questions = load_questions(args.questions, page_counts)
    except ValueError as e:
        sys.exit(str(e))

    answerable = [q for q in questions if q["correct"]]
    if not answerable:
        sys.exit(f"No answerable questions in {args.questions}. Add some first.")

    llm = None
    if args.expansion:
        llm = CachedLLM(build_llm(LLM_MODEL_NAME), LLM_MODEL_NAME)
    versions, expander = build_versions(loader.split_documents(documents), llm)

    # One warm-up search so model start-up time isn't counted.
    versions["Vector + BM25 + re-ranking"](answerable[0]["question"])

    table, details = [], []
    for name, search in versions.items():
        print(f"Running: {name}...")
        rows, seconds = [], 0.0
        uses_llm = name == "Full pipeline with query expansion"
        for item in answerable:
            start = time.perf_counter()
            try:
                docs = search(item["question"])
            except DailyLimitReached as e:
                print(f"\nGroq daily limit reached, skipping this version.\n{e}")
                rows = []
                break
            seconds += time.perf_counter() - start

            retrieved = to_pages(docs)
            rows.append((retrieved, item["correct"]))
            details.append(
                {
                    "version": name,
                    "question": item["question"],
                    "correct": "; ".join(f"{p} p{n}" for p, n in sorted(item["correct"])),
                    "retrieved": "; ".join(f"{p} p{n}" for p, n in retrieved),
                }
            )

        if not rows:
            continue

        # Saved replies and pacing waits make this version's time meaningless.
        timing = "not timed" if uses_llm else f"{seconds / len(answerable):.2f} s"
        table.append(
            (
                name,
                score(lambda r: metrics.hit_at_k(r, TOP_K), rows),
                score(metrics.mrr, rows),
                timing,
            )
        )

    print(
        f"\n{len(answerable)} answerable questions scored, "
        f"{len(questions) - len(answerable)} unanswerable skipped.\n"
    )
    print(f"| Version | Hit@{TOP_K} | MRR@{TOP_K} | Average time |")
    print("|---|---|---|---|")
    for row in table:
        print("| " + " | ".join(row) + " |")

    if expander and expander.failures:
        print(
            f"\nWARNING: query expansion failed on {expander.failures} of "
            f"{len(answerable)} questions, so the last row is NOT valid. "
            "Check your Groq key and limits, then run again."
        )

    out = EVAL_DIR / "results.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=details[0])
        writer.writeheader()
        writer.writerows(details)
    print(f"\nPer-question results: {out}")


if __name__ == "__main__":
    main()
