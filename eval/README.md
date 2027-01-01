# Evaluating the RAG Document Assistant

This folder measures how well the assistant works, so that a change to chunking,
search or prompts can be judged with numbers instead of a few manual tries.

**Contents:** [What is measured](#what-is-measured) · [Key terms](#key-terms) ·
[Files](#files) · [Setup](#setup) · [Run it](#run-it-step-by-step) ·
[Model limits](#groq-model-limits) · [Your own questions](#writing-your-own-questions) ·
[Problems](#common-problems)

## What is measured

A RAG app answers in two steps, and each can fail on its own:

```
question → 1. SEARCH: pick 5 chunks from the PDFs → 2. ANSWER: the LLM reads them and replies
```

| Step | What we check | Script | Scored by |
|---|---|---|---|
| Search | Is the correct page among the 5 results, and how high? | `run_eval.py` | The script |
| Answer | Is the reply correct? Does it say "not found" when it should? | `run_answers.py` | You, by reading the replies |

Check search first. If the right page is never retrieved, the LLM cannot answer
correctly, however good the prompt is.

### How it works

1. `questions.csv` holds questions with the correct answer and page, written by a
   person who read the PDFs. This is the answer key.
2. A script reads the PDFs in `data/raw/`, splits them into chunks and builds a
   temporary index in memory. Your app's saved index in `data/vectorstore/` is
   not touched.
3. It runs every question and compares what came back with the answer key.

### The four search versions

`run_eval.py` runs the same questions through increasingly complete versions of
the search, so you can see what each part adds.

| Version | What it does | Uses Groq? |
|---|---|---|
| Vector search only | Finds chunks with a similar meaning | No |
| Vector + BM25 | Also matches exact words | No |
| Vector + BM25 + re-ranking | A second model re-orders the best 20 candidates | No |
| Full pipeline with query expansion | The LLM also rephrases the question before searching. This is what the app does | Yes |

## Key terms

- **Chunk**: a piece of a PDF page, up to 1200 characters.
- **Hit@5**: the share of questions where a correct page appears in the 5 results.
  `0.900` means 9 out of 10.
- **MRR@5** (Mean Reciprocal Rank): rewards putting the correct page high. Each
  question scores 1 if the first correct page is in position 1, 1/2 in position 2,
  1/3 in position 3, and so on, or 0 if it is not in the top 5. The scores are
  then averaged.
- **Answerable / unanswerable**: whether the PDFs contain the answer.
  Unanswerable questions test that the assistant says so instead of making one up.

Both scores run from 0 to 1, and higher is better.

## Files

| File | Purpose |
|---|---|
| `questions.csv` | The answer key: 50 questions, 40 answerable and 10 not |
| `run_eval.py` | Scores the search |
| `run_answers.py` | Collects the assistant's answers for you to grade |
| `metrics.py` | Calculates Hit@5 and MRR |
| `groq_budget.py` | Keeps runs within Groq's limits |
| `test_*.py` | Tests that the evaluation code itself is correct |
| `results.csv` | Created by `run_eval`: pages retrieved for each question |
| `answers.csv` | Created by `run_answers`: the reply to each question |
| `llm_cache.json` | Created automatically: saved Groq replies |

The last three, and the `answers.previous.csv` backup, are ignored by git.

## Setup

Run everything from the **project root** (the folder above `eval/`).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For the steps that use Groq (4 and 5), put your key in a `.env` file in the
project root:

```
GROQ_API_KEY=your_groq_api_key_here
```

## Run it step by step

| Step | Command | Groq requests |
|---|---|---|
| 1. Test the code | `python -m unittest eval.test_metrics eval.test_run_eval eval.test_groq_budget` | 0 |
| 2. Score the search | `python -m eval.run_eval` | 0 |
| 3. Look at the misses | open `eval/results.csv` | 0 |
| 4. Add query expansion | `python -m eval.run_eval --expansion` | up to 40 |
| 5. Collect answers | `python -m eval.run_answers` | up to 100, or 60 after step 4 |
| 6. Grade the answers | open `eval/answers.csv` | 0 |

Steps 1 to 3 are free, so start there.

### 1. Test the code

The output should end with `OK`. If not, fix this first, as the scores cannot be
trusted.

### 2. Score the search

The first run downloads the embedding and re-ranking models, so it takes longer.
It ends with a table like this (scores from January 2027; yours may differ):

```
40 answerable questions scored, 10 unanswerable skipped.

| Version | Hit@5 | MRR@5 | Average time |
|---|---|---|---|
| Vector search only         | 0.975 | 0.831 | ... |
| Vector + BM25              | 0.975 | 0.883 | ... |
| Vector + BM25 + re-ranking | 1.000 | 0.988 | ... |
```

How to read it: BM25 did not find any additional pages, but it moved correct ones
higher (MRR rose). Re-ranking found the remaining page and put the correct one
first almost every time.

### 3. Look at the misses

`results.csv` has one row per question and version. Compare the `correct` column
with the `retrieved` column (best result first). When the correct page is low or
missing, read that PDF page and ask why: different wording, a table, an answer
split across two pages?

Each run of `run_eval` overwrites this file. Copy it first if you want to compare
before and after a change.

### 4. Add query expansion

This adds the fourth row to the table. It is not timed, because saved replies and
waiting between requests would distort the time.

If you see `WARNING: query expansion failed`, the fourth row is not valid. Check
your key and limits, then run again.

### 5. Collect answers

Every question, including the unanswerable ones, takes 2 requests: one to expand
the question and one to answer it. The expansions saved in step 4 are reused.

Each line of progress shows `answered`, `not found` or an error. If the daily
limit is reached, the run stops and keeps what it has. Run the same command later
to ask only the remaining questions.

| Option | Effect |
|---|---|
| `--fresh` | Asks every question again. Use it after changing chunking, search or prompts. The old file is copied to `answers.previous.csv` |
| `--no-expansion` | 1 request per question. This differs from your app, so don't mix these answers with normal ones |

Without `--fresh`, questions that already have an answer are skipped, even if you
have changed the pipeline since.

### 6. Grade the answers

The script does not judge correctness. Open `answers.csv` beside `questions.csv`
and mark each reply:

| Question type | A good reply |
|---|---|
| Answerable | Agrees with the `answer` column. "Not found" is a failure here |
| Unanswerable | Says `Answer not found in documents` |

Then count, for example, "36 of 40 correct, 9 of 10 correctly refused". When an
answer is wrong, check the `retrieved` column: a missing page means search failed,
and a correct page means the LLM step failed.

Keep your marks in a separate copy, as the next run rewrites `answers.csv`.

## Groq model limits

The LLM is `openai/gpt-oss-120b` on Groq's free plan. Only query expansion and
answering use it; embedding and re-ranking run on your machine.

| Limit | Value |
|---|---|
| Requests per day | 100 (this account, January 2027) |
| Tokens per minute | 8,000 |
| Tokens per day | 200,000 (published figure, December 2026) |

Limits change and differ between accounts, so check yours at
<https://console.groq.com/settings/limits>. One complete run (steps 4 and 5) can
use all 100 daily requests, and chatting in the app counts against them too.

The evaluation code helps you stay within them:

- **Saved replies**: an identical prompt is never sent twice. This also applies
  with `--fresh`: only prompts that changed cost a request.
- **Pacing**: it waits between requests to stay under the per-minute limit, so
  long pauses are normal.
- **Clean stop**: at a daily limit the run stops instead of producing incomplete
  scores.

Saved replies are matched on model name and prompt only. If you change another
model setting, such as temperature, delete `llm_cache.json`.

## Writing your own questions

Edit `questions.csv` to evaluate your own PDFs (put them in `data/raw/`).

| Column | What to put |
|---|---|
| `question` | The question. Use double quotes if it contains a comma |
| `answer` | The correct answer, in your words |
| `pdf` | File name in `data/raw/`, e.g. `Ethereum-whitepaper.pdf` |
| `page` | Page number as your PDF viewer counts it (first page is 1). Several pages: `4;5` |

For a question the PDFs cannot answer, leave `pdf` and `page` empty:

```csv
question,answer,pdf,page
Who wrote the Ethereum white paper?,Vitalik Buterin,Ethereum-whitepaper.pdf,1
What is the price of ether today?,,,
```

- Aim for about 50 questions: 10 unanswerable and at least 5 about tables.
- Write them from reading the PDFs, not from what the app returns, or the scores
  will look better than they are.
- Use words different from the PDF's for some questions, as real users do.

Saved answers are matched on the question text. If you change only the expected
answer or page, the saved reply is kept.

## Common problems

| Problem | What to do |
|---|---|
| `No module named 'eval'` or `'src'` | Run the command from the project root |
| `GROQ_API_KEY is not set` | Add it to `.env` in the project root |
| `unknown pdf` or `page ... is outside` | Fix the named line in `questions.csv` |
| `Groq daily limit reached` | Wait for the limit to reset, then run the same command |
| A run seems stuck | It is probably pacing requests or downloading models |
