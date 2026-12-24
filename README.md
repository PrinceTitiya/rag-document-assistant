# RAG Document Assistant

Ask questions about PDF documents and get answers grounded in their content, with the pages the answer was drawn from.

This is a Retrieval-Augmented Generation (RAG) application: instead of relying on what a language model memorised, it first searches your documents for the relevant passages, then asks the model to answer from those passages only. It comes with a web chat UI, an HTTP API, a CLI and a Python interface.

**Contents:** [Features](#features) · [Tech stack](#tech-stack) · [How it works](#how-it-works) · [Methodology](#methodology) · [Getting started](#getting-started) · [Usage](#usage) · [Configuration](#configuration) · [Project structure](#project-structure) · [Limitations](#limitations) · [Troubleshooting](#troubleshooting)

## Features

- **Table-aware PDF loading**: real tables are detected and added to the page text as Markdown, so rows and columns stay readable.
- **Query expansion**: the LLM rewrites your question several ways before searching.
- **Hybrid search**: meaning-based (dense) and keyword-based (BM25) retrieval, merged with Reciprocal Rank Fusion.
- **Cross-encoder re-ranking**: a second, more precise model picks the final passages.
- **Grounded answers**: the model is told to use only the retrieved context, and to say `"Answer not found in documents"` otherwise.
- **Source references**: each answer in the UI is tagged with file names and page numbers.
- **Upload and chat**: add a PDF from the browser and it is indexed on the spot.
- **Local embeddings and re-ranking**: both run on your machine. Only the LLM calls go to a hosted service (Groq).
- **Resilience**: transient Groq errors are retried with backoff, and a failed query expansion falls back to the original question.

## Tech stack

| Layer | Technology |
|-------|------------|
| PDF extraction | `pdfplumber` |
| Chunking | LangChain `RecursiveCharacterTextSplitter` |
| Embeddings | `BAAI/bge-small-en-v1.5` via `sentence-transformers` (local) |
| Vector store | Chroma (persisted on disk) |
| Keyword search | BM25 (`rank_bm25`) |
| Re-ranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` (local) |
| LLM | `openai/gpt-oss-120b` on Groq, via `langchain-groq` |
| Retries | `tenacity` |
| API | FastAPI + Uvicorn |
| Frontend | React 19, TypeScript, Vite |

## How it works

The system has two phases: **indexing** (prepare the documents) and **answering** (run once per question).

```
INDEXING
  PDF files
    → extract text page by page, add detected tables as Markdown
    → split into overlapping chunks
    ├─→ embed each chunk locally → Chroma vector store (on disk)
    └─→ tokenize each chunk      → BM25 index (in memory)

ANSWERING
  Question
    → LLM writes up to 3 alternative phrasings
    → for each phrasing and the original:
          dense search (top 20)  +  BM25 search (top 20)
    → Reciprocal Rank Fusion merges up to 8 ranked lists
    → cross-encoder re-ranks the best 20 against the original question
    → top 5 chunks become the context
    → LLM answers from that context only
    → answer + sources
```

`RAGPipeline` (`src/pipeline.py`) wires these steps together and is the single entry point used by the CLI, the API and your own scripts.

## Methodology

### 1. Table-aware extraction

Plain text extraction flattens a table into a stream of words, losing which value belongs to which column. Each page is therefore also scanned for tables, and each genuine one is appended to the page text as Markdown.

The table detector often mistakes ordinary paragraphs and bullet lists for tables, so a candidate is kept only if it:

- has at least 2 non-blank rows and 2 columns,
- has content in at least 2 different columns, and
- has no cell longer than 600 characters (a sign of a whole paragraph in one cell).

### 2. Chunking

Pages are split into chunks of up to **1200 characters** with **200 characters of overlap**, preferring to break at paragraphs, then lines, sentences and words. The overlap keeps an idea that straddles a boundary from being cut off from its context. Each chunk keeps its source file and page, and never spans two pages.

### 3. Two kinds of search

| | Dense search | BM25 |
|---|---|---|
| Matches on | Meaning | Exact words |
| Good at | Paraphrases, synonyms | Names, acronyms, technical terms |
| Weak at | Rare or exact terms | Wording that differs from the question |

Running both covers each one's blind spot.

### 4. Query expansion

Both searches still depend on how the question is worded. A passage can explain *proof of work* in detail without ever saying *consensus mechanism*. To bridge that gap, the LLM first writes up to 3 more specific or technical variants of the question, and every variant is searched too. These variants are used only for searching, not for answering.

### 5. Reciprocal Rank Fusion (RRF)

Dense and BM25 scores are on different scales and can't simply be added. RRF ignores the scores and uses only each chunk's position in each list:

```
score(chunk) = Σ 1 / (60 + rank)      summed over every list containing the chunk
```

Chunks ranked well by several searches rise to the top.

### 6. Cross-encoder re-ranking

Embedding search encodes the question and the passage separately, which is fast but approximate. A cross-encoder reads the two **together**, which is more accurate but too slow to run on every chunk. So it is applied only to the 20 best fused candidates, scored against your original question, and the top 5 are kept.

### 7. Grounded generation

The 5 chunks, each labelled with its source and page, go into a prompt that instructs the model to use only that context, not to invent anything, and to reply `"Answer not found in documents"` when the context doesn't contain the answer. The model runs at temperature 0.2 with low reasoning effort to keep answers focused and token use down. This reduces hallucination but does not guarantee against it.

## Getting started

### Prerequisites

- **Python** 3.10 or newer
- **Node.js** 20.19+ or 22.12+ (only for the web UI)
- A **Groq API key**

### Install

```bash
python3 -m venv .venv            # Windows: python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt

cd frontend && npm install       # only for the web UI
```

### Configure

Create a `.env` file in the project root:

```bash
GROQ_API_KEY=your_groq_api_key_here
```

No other token is needed. The embedding and re-ranking models are downloaded from Hugging Face on first run and cached.

### Add documents

Put your PDFs in `data/raw/`. The repository includes `Ethereum-whitepaper.pdf` and `Blockchain_For_Beginners.pdf` as examples.

> **The index is not rebuilt automatically.** If you add, change or remove PDFs after the first run, delete `data/vectorstore/` and start again.

## Usage

### Web chat UI (recommended)

```bash
# terminal 1: backend
source .venv/bin/activate
uvicorn src.api:app --reload --port 8000

# terminal 2: frontend
cd frontend
npm run dev
```

Open `http://localhost:5173`. The first backend start takes longer while models download and the documents are indexed.

- Type a question and press **Enter** or **Send** (Shift+Enter adds a new line).
- Click **📎** to upload a PDF. Answers then come from that file only.
- Click **Reset to default** to go back to the documents in `data/raw/`.

Each question is answered on its own: earlier messages are not sent to the model, so follow-ups like "tell me more about it" need to name the subject.

### CLI

```bash
python main.py
```

Asks for one question, prints the answer and exits. It always uses `data/raw/`.

### Python

```python
from src.pipeline import RAGPipeline

pipeline = RAGPipeline()

# Answer only
print(pipeline.query("What is Ethereum and how does it work?"))

# Answer with the chunks' sources
result = pipeline.query_with_sources("Explain the main idea of a blockchain.")
print(result["answer"])
for src in result["sources"]:
    print(src["source"], src["page"])
```

### HTTP API

| Method | Path | Body | Description |
|--------|------|------|-------------|
| `POST` | `/query` | `{"question": "..."}` | Returns `answer` and `sources` from the active documents |
| `POST` | `/upload` | multipart form, field `file` | Indexes a PDF and makes it the active document |
| `POST` | `/reset` | none | Switches back to `data/raw/` |
| `GET` | `/status` | none | Returns `active_source` (file name, or `null` for the default) |

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is a smart contract?"}'
```

Interactive API docs are served at `http://localhost:8000/docs`.

#### How upload works

The API keeps one default pipeline (built from `data/raw/` at startup) and one active pipeline that answers `/query`. An upload saves the file to `data/uploads/`, builds a new pipeline over just that file in its own directory under `data/uploads_vectorstore/<uuid>/`, and makes it active. A separate directory per upload avoids corrupting a Chroma store that an earlier pipeline may still have open.

## Configuration

Defaults in `src/config.py`, which `RAGPipeline(...)` also accepts as arguments:

| Setting | Default | `RAGPipeline` argument |
|---------|---------|------------------------|
| `DATA_DIR` | `data/raw` | `data_dir` |
| `VECTORSTORE_DIR` | `data/vectorstore` | `persist_dir` |
| `EMBEDDING_MODEL_NAME` | `BAAI/bge-small-en-v1.5` | `embedding_model_name` |
| `LLM_MODEL_NAME` | `openai/gpt-oss-120b` | `llm_model_name` |

Tuning values are set in the components themselves:

| Setting | Default | Where to change it |
|---------|---------|--------------------|
| Chunk size / overlap | 1200 / 200 | `DocumentLoader` in `src/document_loader.py` |
| Final chunks (`k`) / candidates (`fetch_k`) | 5 / 20 | `src/pipeline.py` |
| RRF constant, re-ranker, query variants | 60, on, 3 | `RAGRetriever` in `src/retriever.py` |
| Temperature / top-p | 0.2 / 0.9 | `src/pipeline.py` |

After changing chunking or the embedding model, delete `data/vectorstore/` so it is rebuilt.

## Project structure

```
rag-document-assistant/
├── src/
│   ├── config.py               # Central defaults and API key loading
│   ├── pipeline.py             # RAGPipeline: connects all components
│   ├── document_loader.py      # PDF extraction, table handling, chunking
│   ├── embedding_manager.py    # Local embedding model
│   ├── vectorstore_manager.py  # Create or load the Chroma store
│   ├── llm.py                  # Shared Groq client and retry policy
│   ├── query_expander.py       # Alternative phrasings of the question
│   ├── retriever.py            # Dense + BM25, RRF, re-ranking
│   ├── generator.py            # Prompt construction and answering
│   └── api.py                  # FastAPI server
├── frontend/src/               # React chat UI (App.tsx holds the whole interface)
├── data/raw/                   # Default PDFs
├── notebook/                   # Early exploration, not used at runtime
├── main.py                     # CLI entry point
└── requirements.txt
```

The vector store and upload folders under `data/` are created at runtime and gitignored.

## Limitations

This is a local, single-user project, not a production deployment.

- **No authentication or per-user state.** An upload in one browser tab changes what every client is answered from. Don't expose the API to a network.
- **No conversation memory.** Every question is independent.
- **Sources are the retrieved chunks**, not verified citations. The same page can appear more than once, and sources are listed even when the answer is "not found".
- **Text-based PDFs only.** Scanned pages need OCR first.
- **Groq quota.** Each question makes two LLM calls. The published free-plan limits for `openai/gpt-oss-120b` (checked December 2026) are 8,000 tokens per minute and 200,000 per day.
- **Upload indexes accumulate** until the server restarts.
- **No automated tests or retrieval evaluation** yet, so answer quality has not been measured.

## Troubleshooting

| Problem | What to do |
|---------|------------|
| `GROQ_API_KEY is not set` | Add it to `.env` in the project root |
| Rate limit error | Short limits are retried automatically. If the daily quota (TPD) is used up, wait for it to reset |
| New PDFs are ignored | Delete `data/vectorstore/` and restart |
| Dimension mismatch error after changing the embedding model | Delete `data/vectorstore/` and restart |
| Frontend can't reach the backend | Run the API on port 8000 and open the UI at `http://localhost:5173`, the only origin allowed by CORS |
| `Couldn't index this PDF` | The file probably has no extractable text (an image-only scan) |
| Import errors | Re-run `pip install -r requirements.txt` or `npm install` |
