"""
groq_client.py — Groq API client for fast LLM inference.

Uses Llama-3.3-70B via Groq's API for fast, high-quality answers.
Supports both standard (blocking) and streaming responses.

🔧 EDIT MARKER:
  - GROQ_MODEL: Change to "llama-3.1-8b-instant" for faster/cheaper, or
    "mixtral-8x7b-32768" for longer context
  - temperature: 0.1 for factual answers, 0.7 for creative
  - max_tokens: Max response length
"""

import os
import logging
from groq import Groq

logger = logging.getLogger(__name__)


def get_groq_client() -> Groq:
    """
    Initializes (or returns) the Groq client.
    Requires GROQ_API_KEY in environment variables (.env file).
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found in environment variables")
    return Groq(api_key=api_key)


def ask_groq(prompt: str) -> str:
    """
    Sends a prompt to Groq and returns the complete response.
    Blocking call — waits for full response.

    Args:
        prompt: Full prompt string (including system instructions + context)

    Returns:
        Response text from the LLM
    """
    client = get_groq_client()
    model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=2048,
    )

    return response.choices[0].message.content


def ask_groq_stream(prompt: str):
    """
    Sends a prompt to Groq and yields response tokens as they arrive.
    Used for real-time streaming to the frontend via SSE.

    Args:
        prompt: Full prompt string

    Yields:
        Response tokens (strings) one by one
    """
    client = get_groq_client()
    model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    stream = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=2048,
        stream=True,
    )

    for chunk in stream:
        if chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content
