# DocChat: RAG over your PDFs

Ask questions about your own PDFs and get answers **grounded in the documents**, with the file name and page number as sources. Works with text PDFs and scanned PDFs (English + Telugu OCR).

![DocChat screenshot](docs/screenshot.png)

## Features

- **Retrieval-Augmented Generation**: answers come only from your documents; if the answer isn't there, the app says so instead of guessing.
- **Scanned PDFs**: pages without text are read with OCR (EasyOCR, Telugu + English).
- **Multilingual search**: local multilingual embedding model, no embedding API cost.
- **Multiple documents**: search all of them, or pick one document to ask about.
- **Summaries**: "summarize" / "key points" questions sample passages across the whole document.
- **Background indexing**: live page progress, time estimate, and cancel with one click.
- **Sources with relevance scores** under every answer.
- **Evaluation script** to measure retrieval quality (hit rate, MRR).

## How it works

```mermaid
flowchart LR
    A[PDF upload] --> B[Read pages<br/>text or OCR]
    B --> C[Split into chunks]
    C --> D[Embed chunks<br/>sentence-transformers]
    D --> E[(Chroma<br/>vector DB)]
    Q[Question] --> F[Embed question]
    F --> E
    E --> G[Top matching chunks]
    G --> H[LLM via Groq API<br/>answer from context only]
    H --> I[Answer + sources]
```

## Tech stack

| Part | Tool |
|---|---|
| Backend API | FastAPI |
| UI | Streamlit |
| Vector database | ChromaDB (local, persistent) |
| Embeddings | `paraphrase-multilingual-MiniLM-L12-v2` (runs locally) |
| LLM | Groq (OpenAI-compatible API; model set in `.env`) |
| PDF reading / OCR | PyMuPDF, EasyOCR |

## Project structure

```
.
├── app/
│   ├── config.py      # settings (chunk size, top-k, models)
│   ├── store.py       # embedding model + Chroma collection
│   ├── ingest.py      # PDF -> text/OCR -> chunks -> vectors
│   ├── retrieve.py    # similarity search + overview sampling
│   ├── generate.py    # prompt, LLM call, answer cleanup
│   └── main.py        # FastAPI endpoints + background indexing
├── ui.py              # Streamlit chat UI
├── evaluation/        # questions + script to measure retrieval
├── data/              # your PDFs (not committed)
├── requirements.txt
└── .env.example
```

## Setup

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
pip install -r requirements.txt

copy .env.example .env         # Windows  (cp on macOS / Linux)
# open .env and paste your Groq API key
```

Get a free API key at <https://console.groq.com/keys>.

## Run

Two terminals, both with the virtual environment active:

```bash
# 1) backend
uvicorn app.main:app --reload

# 2) UI
streamlit run ui.py
```

Open the Streamlit URL (usually http://localhost:8501), upload a PDF, wait for indexing, then ask questions. API docs: http://127.0.0.1:8000/docs

## API

| Endpoint | Purpose |
|---|---|
| `POST /upload` | Save a PDF and start indexing in the background |
| `GET /status` | Progress of the current indexing job |
| `POST /cancel` | Stop the running indexing job |
| `GET /documents` | List indexed documents |
| `POST /ask` | Ask a question |

Example:

```json
POST /ask
{"question": "What is the probation period?", "sources": null}
```

```json
{
  "question": "What is the probation period?",
  "answer": "...",
  "found": true,
  "searched_in": ["all documents"],
  "sources": [{"source": "handbook.pdf", "page": 3, "score": 0.82, "text": "..."}]
}
```

`sources: null` searches all documents; pass `["file.pdf"]` to search one.

## Evaluation

Retrieval quality is measured on a question set against the indexed documents (`evaluation/run_eval.py`):

| Chunk size | Overlap | Top-K | Hit rate | MRR |
|---|---|---|---|---|
| 800 | 100 | 4 | _fill in_ | _fill in_ |
| 400 | 60 | 5 | _fill in_ | _fill in_ |

_Hit rate: the correct page appears in the top-K results. MRR: how high the correct page ranks on average._

## Limitations

- OCR on CPU is slow (several seconds per scanned page).
- Only PDFs are supported so far.
- The embedding model reads roughly the first 128 tokens of a chunk, so chunks are kept short.
- It retrieves text; it is not suited to calculations over tables.

## Roadmap

- [ ] Word, Excel and text file support
- [ ] Hybrid search (keyword + vector) and re-ranking
- [ ] Delete-document button
- [ ] Conversation memory

## License

MIT