"""
table_parser.py — Structured table extraction using LlamaParse.

Converts PDF tables into Markdown format so structured data (financial
reports, comparison tables, metrics) is preserved in retrieval.

🔧 EDIT MARKER:
  - result_type="markdown" — change to "text" if Markdown formatting causes issues
  - LlamaParse requires LLAMA_CLOUD_API_KEY in .env
  - Falls back gracefully if API key is missing (returns empty string)
"""

import os
import logging

logger = logging.getLogger(__name__)


def parse_pdf_tables(pdf_path: str) -> str:
    """
    Extracts tables from a PDF using LlamaParse (Markdown mode).
    
    Args:
        pdf_path: Path to the PDF file on disk
    
    Returns:
        Combined Markdown text with table structure preserved.
        Returns empty string if API key missing or parsing fails.
    """
    api_key = os.getenv("LLAMA_CLOUD_API_KEY")
    if not api_key:
        logger.warning("LLAMA_CLOUD_API_KEY not set — skipping table parsing")
        return ""

    try:
        from llama_parse import LlamaParse

        parser = LlamaParse(
            result_type="markdown",
            api_key=api_key,
            verbose=False
        )

        parsed_docs = parser.load_data(pdf_path)

        # Combine all parsed pages into one text block
        combined = []
        for doc in parsed_docs:
            if doc.text and doc.text.strip():
                combined.append(doc.text)

        if combined:
            logger.info(f"LlamaParse extracted {len(combined)} pages with table content")
            return "\n\n".join(combined)

        return ""

    except Exception as e:
        logger.error(f"LlamaParse error: {e}")
        return ""
