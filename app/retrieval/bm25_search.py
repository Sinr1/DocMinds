"""
bm25_search.py — Pure-Python BM25 keyword search.

BM25 (Best Matching 25) is a classical information retrieval algorithm
that scores documents by keyword overlap with the query. Unlike FAISS
(semantic), BM25 excels at finding exact terms, numbers, acronyms, and
proper nouns — e.g. "2.5%", "LSTM", "Figure 3".

This is a manual implementation (no LangChain wrapper) so it's stable
across package versions and easier to understand.

🔧 EDIT MARKER:
  - _tokenize(): Customize tokenization (stemming, stopwords) if needed
  - k1 / b parameters: Standard BM25 tuning values
"""

import re
import math
from rank_bm25 import BM25Okapi


def _tokenize(text: str) -> list:
    """
    Simple lowercase word tokenizer for BM25.
    Preserves numbers like "2.5%" and acronyms like "LSTM".
    """
    return re.findall(r"\w+(?:\.\w+)*", text.lower())


def build_bm25_index(chunks: list) -> dict:
    """
    Builds a BM25 index over the chunk collection.
    
    Args:
        chunks: List of Document objects (with page_content) or strings
    
    Returns:
        dict with:
          - "bm25": BM25Okapi instance
          - "docs": original chunks (aligned with BM25 corpus)
          - "texts": plain text version of each chunk
    """
    texts = []
    for c in chunks:
        if hasattr(c, "page_content"):
            texts.append(c.page_content)
        else:
            texts.append(str(c))

    tokenized_corpus = [_tokenize(t) for t in texts]

    bm25 = BM25Okapi(tokenized_corpus, k1=1.5, b=0.75)

    return {
        "bm25": bm25,
        "docs": chunks,
        "texts": texts
    }


def bm25_search(query: str, bm25_index: dict, k: int = 4, allowed_sources: list = None) -> list:
    """
    Searches the BM25 index and returns top-k matching documents.
    
    Args:
        query: Search query string
        bm25_index: dict from build_bm25_index()
        k: Number of results to return
        allowed_sources: Optional list of filenames to restrict search to
    
    Returns:
        List of Document objects (top-k results)
    """
    bm25 = bm25_index["bm25"]
    docs = bm25_index["docs"]
    texts = bm25_index["texts"]

    tokenized_query = _tokenize(query)
    scores = bm25.get_scores(tokenized_query)

    # Rank by BM25 score
    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    results = []
    for i in ranked_indices:
        # Apply source filter if specified
        if allowed_sources is not None:
            doc = docs[i]
            source = doc.metadata.get("source") if hasattr(doc, "metadata") else None
            if source not in allowed_sources:
                continue

        results.append(docs[i])
        if len(results) >= k:
            break

    return results
