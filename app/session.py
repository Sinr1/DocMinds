"""
session.py — In-memory session state for DocMind.

Tracks the active vectorstore, conversation history, and document metadata
across API calls. State is per-process (resets on server restart).

🔧 EDIT MARKER: Change VECTORSTORE_PATH to customize where FAISS index is saved.
"""

import os
import shutil
from pathlib import Path

# ── Session State (singleton module vars — stays alive as long as the server runs)

vectorstore = None          # FAISS index object
bm25_index = None           # BM25 index object
chunks = []                 # All chunk Documents (for BM25 + citation tracking)
doc_names = []              # List of uploaded PDF filenames
chunk_count = 0             # Total number of chunks
conversation_history = []   # List of {"role": "user"/"assistant", "content": str}
reranker = None             # Cross-encoder model (lazy loaded)
active_pdf_name = None      # Name of the most recently uploaded PDF

# ── Config (editable) 🔧

# Where FAISS index is saved/loaded
VECTORSTORE_PATH = os.getenv("VECTORSTORE_PATH", "vectorstore/db_faiss")

# Number of recent conversation turns to include in prompts
HISTORY_TURNS = 3

# ── Session Management Functions


def reset_session():
    """Clears everything: vectorstore, BM25, history, chunks."""
    global vectorstore, bm25_index, chunks, doc_names, chunk_count
    global conversation_history, reranker, active_pdf_name

    vectorstore = None
    bm25_index = None
    chunks = []
    doc_names = []
    chunk_count = 0
    conversation_history = []
    reranker = None
    active_pdf_name = None

    # Delete saved FAISS index from disk
    if os.path.exists(VECTORSTORE_PATH):
        try:
            shutil.rmtree(VECTORSTORE_PATH)
        except Exception:
            pass


def has_active_session() -> bool:
    """Returns True if a vectorstore is loaded and ready."""
    return vectorstore is not None


def add_conversation_turn(role: str, content: str):
    """Adds a turn to conversation history (caps at 20 turns)."""
    conversation_history.append({"role": role, "content": content})
    if len(conversation_history) > 20:
        conversation_history.pop(0)


def get_recent_history(max_turns: int = None) -> list:
    """Returns the last N conversation turns. Defaults to HISTORY_TURNS."""
    if max_turns is None:
        max_turns = HISTORY_TURNS
    return conversation_history[-max_turns * 2:]  # *2 because user+assistant = 1 exchange
