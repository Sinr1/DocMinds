"""
chunker.py — Document chunking with page metadata preservation.

Splits long documents into smaller chunks for embedding and retrieval.
Each chunk retains its source filename and page number metadata so
citations point to the right location.

🔧 EDIT MARKER:
  - chunk_size: 1200 characters (tuned for mixed PDFs — research papers + reports)
  - chunk_overlap: 200 characters (ensures no concept is split across chunks)
  - separator: ["\n\n", "\n", ".", " ", ""] — tries paragraph breaks first, then sentences
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


def split_documents(documents: list, chunk_size: int = 1200, chunk_overlap: int = 200) -> list:
    """
    Splits LangChain Documents into smaller chunks while preserving metadata.

    Args:
        documents: List of Document objects (one per page)
        chunk_size: Max characters per chunk
        chunk_overlap: Overlap between consecutive chunks

    Returns:
        List of chunked Document objects with preserved metadata
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
        length_function=len,
    )

    all_chunks = []
    for doc in documents:
        splits = splitter.split_text(doc.page_content)
        for split_text in splits:
            all_chunks.append(Document(
                page_content=split_text,
                metadata=doc.metadata  # preserves page + source for citations
            ))

    return all_chunks
