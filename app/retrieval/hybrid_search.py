"""
hybrid_search.py — FAISS + BM25 fusion with cross-encoder re-ranking.

THE HEART OF DOCMIND's RETRIEVAL.

Pipeline:
  1. FAISS (semantic) — finds chunks with similar meaning to the query
  2. BM25 (keyword) — finds chunks with exact term matches
  3. Rank fusion — merges both result lists by combined inverse rank
  4. Cross-encoder re-ranking — scores shortlisted (query, chunk) pairs
     for final precision

Why this matters:
  - Pure semantic search (FAISS) misses exact terms like "2.5%" or "LSTM"
  - Pure keyword search (BM25) misses synonyms and paraphrases
  - FAISS + BM25 together capture both → better recall
  - Cross-encoder re-ranks → better precision (only the truly relevant chunks)

🔧 EDIT MARKER:
  - RERANKER_MODEL: Cross-encoder model name (change for different languages/domains)
  - FUSION_WEIGHTS: [semantic_weight, keyword_weight] — tune if one performs better
"""

import logging
from sentence_transformers import CrossEncoder
from app.session import chunks as session_chunks
from app.retrieval.bm25_search import bm25_search

logger = logging.getLogger(__name__)

# 🔧 Edit these
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
FUSION_WEIGHTS = [0.5, 0.5]  # [FAISS weight, BM25 weight]


def load_reranker():
    """
    Lazy-loads the cross-encoder re-ranker model.
    Only loaded once — subsequent calls return the cached instance.
    """
    from app import session
    if session.reranker is None:
        logger.info(f"Loading cross-encoder: {RERANKER_MODEL}")
        session.reranker = CrossEncoder(RERANKER_MODEL)
    return session.reranker


def hybrid_search(
    query: str,
    k: int = 6,
    allowed_sources: list = None,
    return_score: bool = False
):
    """
    Full hybrid search pipeline: FAISS + BM25 → rank fusion → cross-encoder re-rank.
    
    Args:
        query: The search query
        k: Number of final results to return (widened to k*3 for shortlist)
        allowed_sources: Optional list of filenames to restrict search
        return_score: If True, returns (chunks, top_relevance_score)
    
    Returns:
        List of top-k Document objects (or (chunks, score) if return_score=True)
    """
    from app import session

    if session.vectorstore is None:
        return ([], None) if return_score else []

    # ── Step 1: FAISS semantic search ──
    # Over-fetch (k*4) then filter by source
    raw_faiss_results = session.vectorstore.similarity_search(query, k=k * 4)
    faiss_results = []
    for d in raw_faiss_results:
        if allowed_sources is None:
            faiss_results.append(d)
        else:
            src = d.metadata.get("source") if hasattr(d, "metadata") else None
            if src in allowed_sources:
                faiss_results.append(d)
        if len(faiss_results) >= k * 2:
            break

    # ── Step 2: BM25 keyword search ──
    bm25_results = []
    if session.bm25_index is not None:
        bm25_results = bm25_search(
            query, session.bm25_index,
            k=k * 2,
            allowed_sources=allowed_sources
        )

    # ── Step 3: Rank fusion ──
    # Each result gets a score = 1/(rank+1). Same document from both
    # sources accumulates score. This gives us a merged, ranked shortlist.
    scores = {}
    doc_lookup = {}

    def doc_key(doc):
        return doc.page_content[:100] if hasattr(doc, "page_content") else str(doc)[:100]

    for rank, doc in enumerate(faiss_results):
        key = doc_key(doc)
        scores[key] = scores.get(key, 0) + FUSION_WEIGHTS[0] / (rank + 1)
        doc_lookup[key] = doc

    for rank, doc in enumerate(bm25_results):
        key = doc_key(doc)
        scores[key] = scores.get(key, 0) + FUSION_WEIGHTS[1] / (rank + 1)
        doc_lookup[key] = doc

    ranked_keys = sorted(scores.keys(), key=lambda k_: scores[k_], reverse=True)

    # Shortlist for re-ranking (wider than k, but narrow enough to stay fast)
    shortlist_size = min(len(ranked_keys), k * 3)
    shortlist = [doc_lookup[k_] for k_ in ranked_keys[:shortlist_size]]

    if not shortlist:
        return ([], None) if return_score else []

    # ── Step 4: Cross-encoder re-ranking ──
    # Cross-encoder scores each (query, chunk) pair directly — much more
    # precise than embedding similarity alone.
    reranker = load_reranker()

    pairs = [
        (query, d.page_content if hasattr(d, "page_content") else str(d))
        for d in shortlist
    ]
    ce_scores = reranker.predict(pairs)

    scored = list(zip(shortlist, ce_scores))
    scored.sort(key=lambda x: x[1], reverse=True)

    top_docs = [doc for doc, _ in scored[:k]]
    top_score = float(scored[0][1]) if scored else None

    if return_score:
        return top_docs, top_score
    return top_docs
