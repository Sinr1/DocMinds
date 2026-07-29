"""
embeddings.py — HuggingFace embedding model loader.

Loads the embedding model once and reuses it across the session.
all-MiniLM-L6-v2 is a good balance of speed (CPU) and quality (384-dim).

🔧 EDIT MARKER:
  - MODEL_NAME: Swap for stronger model like "BAAI/bge-small-en-v1.5" or "intfloat/e5-large-v2"
  - Cache is handled by sentence-transformers automatically
"""

import os
from langchain_huggingface import HuggingFaceEmbeddings

# 🔧 Edit to change embedding model
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

_embeddings = None


def load_embeddings() -> HuggingFaceEmbeddings:
    """
    Loads (or returns cached) HuggingFace embedding model.
    Model is loaded once per process — subsequent calls return the same instance.
    """
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name=MODEL_NAME)
    return _embeddings
