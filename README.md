# DocMind — Intelligent Document Q&A

Ask questions about your PDFs and get answers with citations. Works with text, tables, and charts.

## What It Does

Upload a research paper, financial report, or any PDF — then ask questions in plain language. The system searches through the document, finds the relevant sections, and answers with page numbers. If the answer isn't in the document, it says so.

## How It Works

```
PDF Upload → Extract text & tables & charts → Split into chunks → Index for search
                                                                       ↓
User Question → Hybrid Search (meaning + keywords) → Re-rank → LLM → Answer with citations
```

Three things happen when you upload a PDF:

- **Text extraction** — PyMuPDF pulls text from each page with structured formatting
- **Chart understanding** — Gemini Vision describes any charts or diagrams it finds
- **Table extraction** — LlamaParse converts tables into readable Markdown

All of this gets indexed and becomes searchable.

## Tech Stack

- **Backend:** FastAPI (Python)
- **LLMs:** Groq (Llama-3.3-70B) for answering, Gemini 2.5 Flash for chart analysis
- **Search:** FAISS for semantic search + BM25 for keyword search, combined with cross-encoder re-ranking
- **PDF:** PyMuPDF for text, Gemini Vision for charts, LlamaParse for tables
- **Frontend:** Vanilla HTML/CSS/JS — light theme with blue/green accents

## Project Structure

```
DocMind/
├── app/
│   ├── main.py              # FastAPI server entry
│   ├── routes.py            # API routes
│   ├── session.py           # Session state
│   ├── ingestion/           # PDF processing
│   │   ├── pdf_parser.py    # Text extraction via PyMuPDF
│   │   ├── vision.py        # Gemini Vision for charts
│   │   ├── table_parser.py  # LlamaParse tables
│   │   └── pipeline.py      # Orchestrates all three
│   ├── retrieval/           # Search
│   │   ├── embeddings.py    # Sentence transformer model
│   │   ├── chunker.py       # Text splitting
│   │   ├── vector_store.py  # FAISS index
│   │   ├── bm25_search.py   # Keyword search
│   │   └── hybrid_search.py # FAISS + BM25 + re-ranking
│   └── llm/
│       ├── prompts.py       # Prompt templates
│       ├── groq_client.py   # Groq API
│       ├── gemini_client.py # Gemini API
│       └── query_rewriter.py # Follow-up question handling
├── static/                  # Frontend files
│   ├── index.html
│   ├── style.css
│   └── app.js
├── notebooks/               # Learning notebooks
│   ├── 01_pdf_parsing.ipynb
│   ├── 02_embeddings_and_chunking.ipynb
│   ├── 03_hybrid_search.ipynb
│   ├── 04_rag_pipeline.ipynb
│   └── 05_multimodal_vision.ipynb
├── requirements.txt
└── README.md
```

## Setup

**Requirements:** Python 3.11+, API keys for Groq, Gemini, and LlamaParse

```bash
# Clone and navigate
cd DocMind

# Create virtual environment
python -m venv env
source env/bin/activate  # or env\Scripts\activate on Windows

# Install dependencies
pip install -r requirements.txt

# Set up API keys in .env
# GROQ_API_KEY=gsk_your_key
# GEMINI_API_KEY=AIza_your_key
# LLAMA_CLOUD_API_KEY=llx_your_key

# Run the server
uvicorn app.main:app --reload --port 8000
```

Open **http://localhost:8000** in your browser, upload a PDF, and start asking questions.

## Key Decisions

**Why hybrid search?** Semantic search (FAISS) is good at finding conceptually related content but misses exact numbers like "BLEU 28.4" or references like "Figure 3". Keyword search (BM25) catches those exact terms. Combined, both types of queries work reliably.

**Why cross-encoder re-ranking?** The initial FAISS+BM25 search casts a wide net (~18 candidates), then a cross-encoder scores each (question, chunk) pair precisely. This gives better final rankings than either search alone.

**Why three PDF extraction methods?** Not everything in a PDF is text. Charts and tables need separate handling — text extraction misses them entirely.

## Companion Notebooks

The `notebooks/` folder has step-by-step explanations of each component. They're useful for understanding how the pieces work and for interview preparation.

## License

MIT
