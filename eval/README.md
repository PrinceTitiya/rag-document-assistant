# Retrieval evaluation

Measures whether search finds the right page, for four search versions.

## 1. Write the questions (`questions.csv`)

| Column | What to put |
|---|---|
| `question` | The question. Use double quotes if it contains a comma. |
| `answer` | The correct answer, in your words. |
| `pdf` | File name in `data/raw/`, e.g. `Ethereum-whitepaper.pdf` |
| `page` | Page number as your PDF viewer counts it (first page is 1). Several pages: `4;5` |

For a question the PDFs cannot answer, leave `pdf` and `page` empty.

Aim for 50 questions: 10 unanswerable and at least 5 about tables.
Write them from reading the PDFs, not from what the app returns, or the scores
will look better than they are.

## 2. Check the metrics (`metrics.py`)

    python -m unittest eval.test_metrics

## 3. Run

    python -m eval.run_eval              # search scores, no Groq requests
    python -m eval.run_eval --expansion  # adds query expansion
    python -m eval.run_answers           # asks the questions with no saved answer

Run from the project folder with the virtual environment active.

## Staying inside Groq's free plan

Groq counts requests per day as well as tokens. Check your own limits at
https://console.groq.com/settings/limits. In January 2027 this account allowed
100 requests a day for `openai/gpt-oss-120b`, and a full answer run with query
expansion needs up to 100.

- Replies are saved in `llm_cache.json`; an identical prompt is not sent again.
- Calls are spaced to stay under 8,000 tokens a minute.
- A run stops as soon as a daily limit is reached. Run it again later to continue.
- `run_answers --no-expansion` halves the requests, but tests a different setup
  from your app, so don't mix the two in one result.
- After changing chunking, search or prompts, use `run_answers --fresh`.

## Notes

- Only answerable questions are scored here. "Not found" behaviour needs the
  answer step and is measured later.
- MRR is cut off at 5 results, the number the app uses.
- The query expansion version is not timed, because saved replies and pacing
  waits would distort it.
