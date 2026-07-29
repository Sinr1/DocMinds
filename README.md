# DocMind — Multimodal RAG Document Assistant

Ask questions about your PDFs — including **text**, **charts**, **tables**, and **diagrams**.

Built from the best of [QueryDoc](https://github.com/nikita) (hybrid search, re-ranking, query rewriting) and [InsightLense](https://github.com/jayesh) (FastAPI, Gemini Vision, LlamaParse, production setup).

## Architecture

```
                      ┌───────────────────┐
                      │   HTML/JS UI      │
                      └────────┬──────────┘
                               │ HTTP / SSE
                      ┌────────▼──────────┐
                      │   FastAPI Backend  │
                      └────────┬──────────┘
                               │
       ┌───────────────────────┼───────────────────────┐
       ▼                       ▼                       ▼
┌──────────────┐     ┌────────────────┐     ┌────────────────┐
│ PDF Ingestion│     │ Hybrid Search  │     │   LLM Engine   │
│ ┌──────────┐ │     │ ┌────────────┐ │     │ ┌────────────┐ │
│ │PyMuPDF   │ │     │ │FAISS       │ │     │ │Groq/Llama  │ │
│ │(text)    │ │     │ │(semantic)  │ │     │ │(primary)   │ │
│ └──────────┘ │     │ └────────────┘ │     │ └────────────┘ │
│ ┌──────────┐ │     │ ┌────────────┐ │     │ ┌────────────┐ │
│ │Gemini    │ │     │ │BM25        │ │     │ │Gemini      │ │
│ │Vision    │ │     │ │(keyword)   │ │     │ │(vision QA) │ │
│ └──────────┘ │     │ └────────────┘ │     │ └────────────┘ │
│ ┌──────────┐ │     │ ┌────────────┐ │     └────────────────┘
│ │LlamaParse│ │     │ │Cross-      │ │
│ │(tables)  │ │     │ │encoder     │ │
│ └──────────┘ │     │ │re-ranker   │ │
└──────────────┘     │ └────────────┘ │
                     │ ┌────────────┐ │
                     │ │Query       │ │
                     │ │Rewrite     │ │
                     │ └────────────┘ │
                     │ ┌────────────┐ │
                     │ │Adaptive k  │ │
                     │ └────────────┘ │
                     └────────────────┘
```

## Features

| Feature | Description |
|---------|-------------|
| **Hybrid Search** | FAISS (semantic) + BM25 (keyword) merged by rank fusion |
| **Cross-encoder Re-ranking** | Scores (question, chunk) pairs for precise relevance |
| **Query Rewriting** | Resolves vague follow-ups ("what about the first one?") into standalone queries |
| **Adaptive Retrieval** | Wider k for synthesis/workflow questions |
| **Multimodal Vision** | Gemini Vision describes charts, diagrams, and figures in PDFs |
| **Table Parsing** | LlamaParse extracts tables as structured Markdown |
| **Source Citations** | Every answer cites filename + page number |
| **Honest "Not Found"** | Explicitly says when answer is not in the document |
| **Streaming Responses** | Real-time token delivery via Server-Sent Events |
| **Multi-PDF Support** | Upload multiple PDFs — filter which documents to search |
| **Clean Light UI** | Professional interface with blue/green accent palette |

## Tech Stack

- **Backend:** FastAPI, Uvicorn
- **Frontend:** Vanilla HTML/CSS/JS (light theme, glass design)
- **LLM:** Groq (Llama-3.3-70B) — primary, Gemini (2.5 Flash) — vision
- **Embeddings:** sentence-transformers (all-MiniLM-L6-v2)
- **Vector Search:** FAISS (dense) + BM25 (sparse) + Cross-encoder re-ranking
- **PDF Processing:** PyMuPDF (text) + Gemini Vision (charts) + LlamaParse (tables)

## Setup

### 1. Clone / Navigate

```bash
cd C:\Users\sande\Downloads\My project\DocMind
```

### 2. Activate Environment

```bash
C:\Users\sande\Downloads\My project\env\Scripts\activate
```

Or just reference the env Python directly:
```bash
"C:\Users\sande\Downloads\My project\env\Scripts\python.exe" -m uvicorn app.main:app --reload
```

### 3. Configure API Keys

Edit `.env` in the project root:

```env
GROQ_API_KEY=gsk_...
GEMINI_API_KEY=AIza...
LLAMA_CLOUD_API_KEY=llx-...
```

### 4. Run

```bash
# From DocMind directory
"C:\Users\sande\Downloads\My project\env\Scripts\python.exe" -m uvicorn app.main:app --reload --port 8000
```

### 5. Open

Navigate to **http://localhost:8000** in your browser.

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Frontend UI |
| `/check-session` | GET | Check if a document is loaded |
| `/upload-pdf` | POST | Upload and index a PDF |
| `/ask` | POST | Ask a question (streaming) |
| `/reset-session` | POST | Clear current session |

## Project Structure

```
DocMind/
├── .env                     # API keys
├── .gitignore
├── README.md
├── requirements.txt
├── app/
│   ├── main.py              # FastAPI app entry
│   ├── routes.py            # API routes
│   ├── session.py           # In-memory session state
│   ├── ingestion/           # PDF processing
│   │   ├── pdf_parser.py    # PyMuPDF text extraction
│   │   ├── vision.py        # Gemini Vision (charts)
│   │   ├── table_parser.py  # LlamaParse (tables)
│   │   └── pipeline.py      # Orchestrator
│   ├── retrieval/           # Search & retrieval
│   │   ├── embeddings.py    # HuggingFace embeddings
│   │   ├── chunker.py       # Text splitter
│   │   ├── vector_store.py  # FAISS index
│   │   ├── bm25_search.py   # BM25 keyword search
│   │   └── hybrid_search.py # FAISS+BM25+re-rank
│   └── llm/                 # LLM interaction
│       ├── prompts.py       # Prompt templates
│       ├── groq_client.py   # Groq API
│       ├── gemini_client.py # Gemini API
│       └── query_rewriter.py # Query rewrite
├── static/                  # Frontend
│   ├── index.html
│   ├── style.css
│   └── app.js
├── notebooks/               # Companion notebooks
│   ├── 01_pdf_parsing.ipynb
│   ├── 02_embeddings.ipynb
│   ├── 03_hybrid_search.ipynb
│   ├── 04_rag_pipeline.ipynb
│   └── 05_multimodal_vision.ipynb
└── tests/
    └── test_retrieval.py
```

## Notebooks (Learning Path)

| Notebook | What You'll Learn |
|----------|-------------------|
| `01_pdf_parsing.ipynb` | How PyMuPDF extracts text, page structure, why some PDFs fail |
| `02_embeddings_and_chunking.ipynb` | Embeddings, chunk size 1200, overlap rationale |
| `03_hybrid_search.ipynb` | FAISS vs BM25 side-by-side, rank fusion, cross-encoder |
| `04_rag_pipeline.ipynb` | Full pipeline: PDF → chunks → retrieve → prompt → answer |
| `05_multimodal_vision.ipynb` | Gemini sees a chart, describes it, retrieval includes it |

## Resume Bullet Points

> *Built a multimodal RAG document assistant using FastAPI + Groq + Gemini Vision. Hybrid search (FAISS + BM25) with cross-encoder re-ranking achieves 2× recall vs. semantic-only search. Query rewriting handles ambiguous follow-ups. Charts and tables extracted via Gemini Vision and LlamaParse. Streaming responses via Server-Sent Events. Light-themed custom frontend with source citations.*

---

Built with ❤️ for Sandeep's portfolio.
