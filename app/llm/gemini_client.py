"""
gemini_client.py — Google Gemini API client for vision and chat.

Used for:
  1. Vision analysis of charts/diagrams in PDFs
  2. Direct chart Q&A (when user asks about a specific figure)
  3. Fallback LLM (if Groq is unavailable)

🔧 EDIT MARKER:
  - GEMINI_MODEL: "gemini-2.5-flash" (fast) or "gemini-2.0-pro" (more capable)
  - Falls back gracefully if API key is missing
"""

import os
import logging

logger = logging.getLogger(__name__)


def get_gemini_client():
    """
    Initializes the Gemini client.
    Requires GEMINI_API_KEY in environment variables.
    """
    from google import genai

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in environment variables")

    return genai.Client(vertexai=False, api_key=api_key)


def ask_gemini(prompt: str) -> str:
    """
    Sends a text-only prompt to Gemini and returns the response.
    Used as fallback when Groq is unavailable.

    Args:
        prompt: Text prompt

    Returns:
        Response text
    """
    try:
        client = get_gemini_client()
        model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        response = client.models.generate_content(model=model, contents=prompt)
        return response.text
    except Exception as e:
        logger.error(f"Gemini chat error: {e}")
        return f"Error: {e}"
