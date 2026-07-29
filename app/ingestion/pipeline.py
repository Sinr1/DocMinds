"""
pipeline.py — Orchestrates the full PDF ingestion pipeline.

Pipeline flow:
  1. PyMuPDF: Extract text per-page (always runs)
  2. PyMuPDF: Check for images on each page (always runs)
  3. Gemini Vision: Describe charts/diagrams on image-pages (if API key available)
  4. LlamaParse: Extract tables as Markdown (if API key available)
  5. Combine: Merge text + vision + tables into one document per page
  6. Chunk: Split combined text into retrieval-ready chunks
  7. Embed: Generate embeddings for each chunk
  8. Index: Build FAISS vectorstore + BM25 keyword index

🔧 EDIT MARKER:
  - CHUNK_SIZE / CHUNK_OVERLAP: Tune for your document types
  - EMBEDDING_MODEL: Swap for a stronger (slower) model if needed
"""

import os
import logging
import tempfile
import shutil

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from app.ingestion.pdf_parser import (
    extract_documents_from_bytes,
    is_text_extractable,
    check_page_has_images,
    render_page_as_image
)
from app.ingestion.vision import summarize_page_image
from app.ingestion.table_parser import parse_pdf_tables
from app.retrieval.vector_store import build_vectorstore, save_vectorstore
from app.retrieval.bm25_search import build_bm25_index
from app.retrieval.chunker import split_documents

logger = logging.getLogger(__name__)

# 🔧 Edit these to tune chunking behavior
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def process_pdf(pdf_bytes: bytes, filename: str) -> dict:
    """
    Full ingestion pipeline for a single PDF.
    
    Args:
        pdf_bytes: Raw PDF file bytes
        filename: Original filename (for metadata + citations)
    
    Returns:
        dict with:
          - success: bool
          - chunk_count: int
          - error: str (if failed)
    """
    logger.info(f"Starting ingestion: {filename}")

    # ── Step 1: Extract text per-page ──
    text_docs = extract_documents_from_bytes(pdf_bytes, source_name=filename)
    if not is_text_extractable(text_docs):
        return {"success": False, "chunk_count": 0, "error": "No extractable text found in PDF"}

    # ── Step 2: Check which pages have images ──
    visual_pages = check_page_has_images(pdf_bytes)
    logger.info(f"Visual elements found on {len(visual_pages)} pages")

    # ── Step 3: Process tables via LlamaParse (save to temp file) ──
    table_text = ""
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(pdf_bytes)
            temp_path = tmp.name
        table_text = parse_pdf_tables(temp_path)
    except Exception as e:
        logger.warning(f"Table parsing skipped: {e}")
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)

    # ── Step 4: Build combined documents ──
    # For each page: combine extracted text + vision analysis + table data
    combined_docs = []

    for text_doc in text_docs:
        page_num = text_doc.metadata["page"]
        page_content = text_doc.page_content

        # Add vision analysis for pages with images
        if page_num in visual_pages:
            try:
                img_bytes = render_page_as_image(pdf_bytes, page_num)
                vision_text = summarize_page_image(img_bytes, page_num)
                page_content += vision_text
            except Exception as e:
                logger.warning(f"Vision analysis failed for page {page_num}: {e}")

        # Add table content if available
        if table_text:
            # Table text is page-level, add reference
            page_content += f"\n\n[TABLE DATA FROM PAGE {page_num + 1}]\n{table_text[:2000]}\n[END TABLE DATA]"

        combined_docs.append(Document(
            page_content=page_content,
            metadata=text_doc.metadata
        ))

    # ── Step 5: Chunk ──
    chunks = split_documents(combined_docs, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    logger.info(f"Created {len(chunks)} chunks")

    # ── Step 6: Build FAISS vectorstore ──
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = build_vectorstore(chunks, embeddings)
    save_vectorstore(vectorstore, os.getenv("VECTORSTORE_PATH", "vectorstore/db_faiss"))

    # ── Step 7: Build BM25 index ──
    bm25_index = build_bm25_index(chunks)

    # ── Store in session ──
    from app import session
    session.vectorstore = vectorstore
    session.bm25_index = bm25_index
    session.chunks = chunks
    session.doc_names = [filename]
    session.chunk_count = len(chunks)
    session.active_pdf_name = filename

    # Clear conversation history for new document
    session.conversation_history = []

    return {"success": True, "chunk_count": len(chunks), "error": None}
