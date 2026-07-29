"""
routes.py — All API endpoints for DocMind.

Endpoints:
  GET  /              → Serve the frontend UI (index.html)
  GET  /check-session → Check if a document is loaded
  POST /upload-pdf    → Upload and ingest a PDF
  POST /ask           → Ask a question (streaming response via SSE)
  POST /reset-session → Clear current session

🔧 EDIT MARKER:
  - ADAPTIVE_K_KEYWORDS: Tune which question types get wider retrieval
  - DEFAULT_K / WIDE_K: Base and widened retrieval counts
"""

import os
import json
import logging
from pathlib import Path
from fastapi import APIRouter, File, UploadFile, Form, Request
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from app import session
from app.ingestion.pipeline import process_pdf
from app.retrieval.hybrid_search import hybrid_search
from app.retrieval.vector_store import search
from app.llm.groq_client import ask_groq_stream
from app.llm.prompts import build_answer_prompt
from app.llm.query_rewriter import rewrite_query

logger = logging.getLogger(__name__)
router = APIRouter()

# 🔧 Edit these to tune retrieval behavior
DEFAULT_K = 6
WIDE_K = 10
ADAPTIVE_K_KEYWORDS = [
    "workflow", "process", "steps", "applications", "types of", "ways",
    "how is", "how are", "what are the main", "summarize", "overview",
    "explain", "tell me about"
]


def _needs_wider_retrieval(question: str) -> bool:
    """Detects synthesis/workflow questions that benefit from more chunks."""
    q = question.lower()
    return any(kw in q for kw in ADAPTIVE_K_KEYWORDS)


# ── Serve Frontend ─────────────────────────────────────────────────────────────

@router.get("/")
async def serve_ui():
    """Serves the main DocMind frontend."""
    ui_path = Path(__file__).parent.parent / "static" / "index.html"
    if ui_path.exists():
        return FileResponse(str(ui_path))
    return JSONResponse({"error": "Frontend not found"}, status_code=404)


# ── Session Management ─────────────────────────────────────────────────────────

@router.get("/check-session")
async def check_session():
    """Returns whether a document is loaded and ready for questions."""
    return {"ready": session.has_active_session()}


@router.post("/reset-session")
async def reset_session():
    """Clears the current document, vectorstore, and conversation history."""
    session.reset_session()
    return {"success": True}


# ── PDF Upload ─────────────────────────────────────────────────────────────────

@router.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    """
    Upload a PDF document for processing.
    
    1. Validates file type
    2. Reads file bytes
    3. Runs the full ingestion pipeline (text + vision + tables → chunks → index)
    
    Returns:
        {"success": bool, "chunks": int, "error": str or null}
    """
    if not file.filename.lower().endswith(".pdf"):
        return JSONResponse(
            {"success": False, "chunks": 0, "error": "Only PDF files are supported"},
            status_code=400
        )

    try:
        pdf_bytes = await file.read()
        result = process_pdf(pdf_bytes, file.filename)
        return result
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        return JSONResponse(
            {"success": False, "chunks": 0, "error": str(e)},
            status_code=500
        )


# ── Ask Question (Streaming) ───────────────────────────────────────────────────

def _generate_stream(question: str):
    """
    Generator that yields SSE-formatted tokens for the streaming response.
    
    Pipeline: rewrite query → adaptive k → hybrid search → build prompt →
              Groq streaming → citations
    """
    try:
        # Step 1: Check if we have a document loaded
        if not session.has_active_session():
            yield f"data: {json.dumps({'error': 'Please upload a PDF first'})}\n\n"
            yield f"data: {json.dumps({'done': True})}\n\n"
            return

        # Step 2: Rewrite vague follow-ups into standalone queries
        search_query = rewrite_query(question)

        # Step 3: Adaptive retrieval width
        k = WIDE_K if _needs_wider_retrieval(question) else DEFAULT_K

        # Step 4: Hybrid search (FAISS + BM25 + re-rank)
        relevant_chunks, relevance_score = hybrid_search(
            search_query, k=k, return_score=True
        )

        if not relevant_chunks:
            answer = "I could not find this in the document."
            session.add_conversation_turn("user", question)
            session.add_conversation_turn("assistant", answer)
            yield f"data: {json.dumps({'token': answer, 'citations': [], 'done': False})}\n\n"
            yield f"data: {json.dumps({'done': True})}\n\n"
            return

        # Step 5: Build conversation history string
        history_str = ""
        if session.conversation_history:
            lines = []
            for msg in session.conversation_history[-6:]:
                role = "User" if msg["role"] == "user" else "Assistant"
                lines.append(f"{role}: {msg['content']}")
            history_str = "\n".join(lines)

        # Step 6: Build prompt and get citations
        prompt = build_answer_prompt(question, relevant_chunks, history_str)

        # Extract citations
        citations_set = set()
        citation_list = []
        for doc in relevant_chunks:
            if hasattr(doc, "metadata"):
                source = doc.metadata.get("source", "document")
                page = doc.metadata.get("page_label")
                if page:
                    key = (source, page)
                    if key not in citations_set:
                        citations_set.add(key)
                        citation_list.append({"source": source, "page": page})

        # Step 7: Stream tokens from Groq
        full_answer = ""
        not_found_phrases = ["i could not find", "not in the context", "not in the document"]

        try:
            for token in ask_groq_stream(prompt):
                if token:
                    full_answer += token
                    # Check if this is a "not found" answer
                    is_not_found = any(phrase in full_answer.lower() for phrase in not_found_phrases)
                    payload = {
                        "token": token,
                        "citations": [] if is_not_found else citation_list,
                        "done": False
                    }
                    yield "data: " + json.dumps(payload) + "\n\n"
        except Exception as e:
            logger.error(f"Groq streaming error: {e}")
            payload = {"token": "[Error: " + str(e) + "]", "citations": [], "done": False}
            yield "data: " + json.dumps(payload) + "\n\n"

        # Step 8: Save to conversation history
        session.add_conversation_turn("user", question)
        session.add_conversation_turn("assistant", full_answer)

        # Done signal
        yield f"data: {json.dumps({'done': True})}\n\n"

    except Exception as e:
        logger.error(f"Stream error: {e}")
        yield f"data: {json.dumps({'error': str(e), 'done': True})}\n\n"


@router.post("/ask")
async def ask_question(question: str = Form(...)):
    """
    Ask a question about the loaded document.
    Returns a streaming Server-Sent Events (SSE) response.

    Each event is a JSON line: {"token": "...", "citations": [...], "done": false}
    Final event: {"done": true}

    Usage from frontend: EventSource or fetch with ReadableStream
    """
    return StreamingResponse(
        _generate_stream(question),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )
