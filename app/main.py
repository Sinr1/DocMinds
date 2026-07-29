"""
main.py — FastAPI application entry point.

Starts the DocMind server with CORS, static file serving, and all routes.
Run with: uvicorn app.main:app --reload

🔧 EDIT MARKER:
  - host/port: Change in terminal command, not here
  - CORS origins: Restrict to specific domains in production
"""

import os
import logging
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

# Load environment variables from .env (must happen before any imports)
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="DocMind",
    description="Multimodal RAG Document Assistant — Ask questions about your PDFs, including charts and tables.",
    version="1.0.0"
)

# ── CORS Middleware ──
# Allows the frontend (even from different origins) to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 🔧 Restrict in production: ["http://localhost:8000"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Static Files (Frontend) ──
static_dir = Path(__file__).parent.parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
    logger.info(f"Serving static files from: {static_dir}")


# ── Ensure vectorstore directory exists ──
vectorstore_path = os.getenv("VECTORSTORE_PATH", "vectorstore/db_faiss")
os.makedirs(os.path.dirname(vectorstore_path), exist_ok=True)


# ── Import and include routes ──
from app.routes import router
app.include_router(router)


@app.on_event("startup")
async def startup():
    """Log startup info."""
    logger.info("DocMind server starting...")
    logger.info(f"Groq model: {os.getenv('GROQ_MODEL', 'llama-3.3-70b-versatile')}")
    logger.info(f"Gemini model: {os.getenv('GEMINI_MODEL', 'gemini-2.5-flash')}")
    logger.info(f"Groq API key set: {bool(os.getenv('GROQ_API_KEY'))}")
    logger.info(f"Gemini API key set: {bool(os.getenv('GEMINI_API_KEY'))}")
    logger.info(f"LlamaParse API key set: {bool(os.getenv('LLAMA_CLOUD_API_KEY'))}")
    logger.info("DocMind ready!")
