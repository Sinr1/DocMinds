"""
vision.py — Gemini Vision API integration for chart/figure understanding.

Takes a PDF page image → sends to Gemini 2.5 Flash → returns structured
text description of charts, diagrams, tables, and spatial layout.

🔧 EDIT MARKER: 
  - Model: gemini-2.5-flash (change to gemini-2.0-pro if more accuracy needed)
  - RATE_LIMIT_DELAY: seconds to wait between API calls (free tier quota mgmt)
  - Prompt template in _build_vision_prompt() — customize for your use case
"""

import os
import base64
import time
import logging

logger = logging.getLogger(__name__)

# 🔧 Configurable
RATE_LIMIT_DELAY = 2.5  # seconds between vision API calls (avoid rate limits)


def _build_vision_prompt() -> str:
    """
    Structured prompt for Gemini Vision analysis.
    Designed to extract maximum information about diagrams, charts, and tables.
    """
    return """Analyze this image in detail and describe ALL of the following:

1. LAYOUT & STRUCTURE: Describe the spatial arrangement — what is at the center, what surrounds it, how elements are positioned relative to each other (top, bottom, left, right, inside, outside, overlapping).

2. If it is a DIAGRAM (e.g. lifecycle, model, framework, flowchart):
   - List EVERY labeled element with its exact position in the diagram.
   - Explicitly state what element is at the CENTER of the diagram (if any).
   - Describe what is at the top, bottom, left, right, and middle.
   - Describe the overall shape or structure (circle, triangle, arrow, grid, etc.).

3. If it is a CHART or GRAPH:
   - Extract specific numbers, percentages, and values shown.
   - Describe trends, axis labels, legend meanings, and data series.

4. If it is a TABLE:
   - Summarize key rows and columns with their values.
   - Highlight important comparisons between columns (e.g. different years).

5. CONNECTIONS & ARROWS:
   - Describe every arrow, line, or connector — what it links and its direction.
   - Note whether arrows are single-headed, double-headed, curved, or straight.

6. TEXT LABELS:
   - List all visible text labels exactly as written in the image.

Be extremely specific about positions and relationships. Do not omit any labeled element."""


def summarize_page_image(image_bytes: bytes, page_num: int) -> str:
    """
    Sends a PDF page image to Gemini Vision and returns a structured description.

    Args:
        image_bytes: PNG bytes of the rendered page
        page_num: 0-indexed page number (for logging/error messages)

    Returns:
        Formatted string: "[VISUAL ANALYSIS OF PAGE X]\n<description>\n[END VISUAL ANALYSIS]"
        Returns empty string on failure or rate limit.
    """
    try:
        from google import genai
        from google.genai import types

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            logger.warning("GEMINI_API_KEY not set — skipping vision analysis")
            return ""

        client = genai.Client(vertexai=False, api_key=api_key)
        model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

        # Rate limit delay
        time.sleep(RATE_LIMIT_DELAY)

        response = client.models.generate_content(
            model=model,
            contents=[
                types.Part.from_bytes(
                    data=image_bytes,
                    mime_type="image/png",
                ),
                _build_vision_prompt()
            ]
        )

        description = response.text

        # Check for rate limit / quota errors
        if "429" in description or "quota" in description.lower() or "resource exhausted" in description.lower():
            logger.warning(f"Vision rate limit hit on page {page_num + 1}")
            return ""

        return f"\n\n[VISUAL ANALYSIS OF PAGE {page_num + 1}]\n{description}\n[END VISUAL ANALYSIS]\n"

    except Exception as e:
        logger.error(f"Gemini Vision error on page {page_num + 1}: {e}")
        return ""
