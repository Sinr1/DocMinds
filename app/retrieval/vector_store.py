"""
vector_store.py — FAISS vectorstore build, save, load, and search.

FAISS (Facebook AI Similarity Search) stores chunks as dense vectors
and retrieves the most semantically similar ones to a query.

🔧 EDIT MARKER:
  - allow_dangerous_deserialization=True — required for pickle-based FAISS loading
  - Change retriever k in search_kwargs to tune recall vs precision
"""

import os
import logging
from langchain_community.vectorstores import FAISS
from app.retrieval.embeddings import load_embeddings

logger = logging.getLogger(__name__)


def build_vectorstore(chunks: list, embeddings=None) -> FAISS:
    """
    Builds a FAISS vectorstore from chunks.
    
    Args:
        chunks: List of str or Document objects
        embeddings: HuggingFaceEmbeddings instance (loaded automatically if None)
    
    Returns:
        FAISS vectorstore ready for similarity search
    """
    if embeddings is None:
        embeddings = load_embeddings()

    if chunks and hasattr(chunks[0], "page_content"):
        return FAISS.from_documents(chunks, embeddings)
    return FAISS.from_texts(chunks, embeddings)


def save_vectorstore(vectorstore: FAISS, path: str):
    """
    Saves FAISS index to disk.
    Creates directory if it doesn't exist.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    vectorstore.save_local(path)
    logger.info(f"Vectorstore saved to {path}")


def load_vectorstore(path: str):
    """
    Loads FAISS index from disk.
    Returns None if path doesn't exist.
    """
    if not os.path.exists(path):
        return None

    try:
        embeddings = load_embeddings()
        return FAISS.load_local(
            path,
            embeddings,
            allow_dangerous_deserialization=True
        )
    except Exception as e:
        logger.error(f"Failed to load vectorstore: {e}")
        return None


def search(query: str, vectorstore: FAISS, k: int = 4) -> list:
    """
    Plain FAISS-only semantic search (no BM25, no re-ranking).
    Used as fallback when hybrid retriever is not available.
    """
    return vectorstore.similarity_search(query, k=k)
