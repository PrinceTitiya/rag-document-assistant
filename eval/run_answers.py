"""
Ask the full pipeline every question and save its answers for grading.

    python -m eval.run_answers                 # only questions with no saved answer
    python -m eval.run_answers --no-expansion  # 1 request per question, not 2
    python -m eval.run_answers --fresh         # ask all again, after changing the pipeline

Writes eval/answers.csv. Judging whether an answer is correct is done by a
person (or a model you spot-check); this script only counts "not found" replies.
"""

import argparse
import csv
import shutil

from langchain_chroma import Chroma

from eval.groq_budget import CachedLLM, DailyLimitReached
from eval.run_eval import EVAL_DIR, TOP_K, FETCH_K, CountingExpander, load_questions, to_pages
from src.config import DATA_DIR, EMBEDDING_MODEL_NAME, LLM_MODEL_NAME
from src.document_loader import DocumentLoader
from src.embedding_manager import EmbeddingManager
from src.generator import RAGGenerator
from src.llm import build_llm
from src.query_expander import QueryExpander
from src.retriever import RAGRetriever

NOT_FOUND = "answer not found in documents"


def saved_answers(path):
    """Rows from an earlier run that got an answer, keyed by question."""
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {r["question"]: r for r in csv.DictReader(f) if r["app_answer"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--no-expansion", action="store_true")
    args = parser.parse_args()
    out = EVAL_DIR / "answers.csv"
    if args.fresh and out.exists():
        shutil.copy(out, EVAL_DIR / "answers.previous.csv")
    saved = {} if args.fresh else saved_answers(out)

    loader = DocumentLoader(DATA_DIR)
    documents = loader.load_documents()
    page_counts = {}
    for doc in documents:
        name = doc.metadata["source"].rsplit("/", 1)[-1]
        page_counts[name] = max(page_counts.get(name, 0), doc.metadata["page"])
    questions = load_questions(EVAL_DIR / "questions.csv", page_counts)

    chunks = loader.split_documents(documents)
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=EmbeddingManager(EMBEDDING_MODEL_NAME).get_embedding_model(),
        collection_name="eval_answers",
    )
    llm = CachedLLM(build_llm(LLM_MODEL_NAME), LLM_MODEL_NAME)
    retriever = RAGRetriever(vectorstore, chunks, k=TOP_K, fetch_k=FETCH_K, llm=None)
    expander = CountingExpander(QueryExpander(llm))
    if not args.no_expansion:
        retriever.query_expander = expander
    generator = RAGGenerator(retriever, llm)

    todo = sum(item["question"] not in saved for item in questions)
    per_question = 1 if args.no_expansion else 2
    print(f"{len(questions) - todo} saved answers kept, {todo} to ask: "
          f"up to {todo * per_question} Groq requests.")

    fields = ["number", "question", "answerable", "expansion",
              "app_answer", "retrieved", "error"]
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        # Write the saved answers first, so stopping again can't lose them.
        for number, item in enumerate(questions, start=1):
            if item["question"] in saved:
                writer.writerow({**saved[item["question"]], "number": number})
        f.flush()
        for number, item in enumerate(questions, start=1):
            if item["question"] in saved:
                continue
            row = {"number": number, "question": item["question"],
                   "answerable": bool(item["correct"]),
                   "expansion": not args.no_expansion}
            try:
                docs = retriever.retrieve(item["question"])
                row["retrieved"] = "; ".join(f"{p} p{n}" for p, n in to_pages(docs))
                row["app_answer"] = generator._generate_from_docs(item["question"], docs)
            except DailyLimitReached as e:
                print(f"\nGroq daily limit reached. Saved answers are kept; run "
                      f"this again later.\n{e}")
                break
            except Exception as e:  # keep the answers already collected
                row["error"] = f"{type(e).__name__}: {e}"
            writer.writerow(row)
            f.flush()
            status = row.get("error") or (
                "not found" if NOT_FOUND in row["app_answer"].lower() else "answered")
            print(f"{number}/{len(questions)} {status[:80]}", flush=True)

    print(f"Groq requests used: {llm.requests}, replies reused: {llm.cache_hits}, "
          f"query expansion failures: {expander.failures}")


if __name__ == "__main__":
    main()
