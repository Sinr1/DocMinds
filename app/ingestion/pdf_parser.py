"""
pdf_parser.py — Text extraction from PDFs using PyMuPDF.

Extracts text per-page as LangChain Document objects with metadata
(filename, page number) for citation tracking. Handles both file paths
and in-memory bytes.

🔧 EDIT MARKER: PyMuPDF (fitz) is the parser. For scanned/image-only PDFs
(no text layer), this returns empty — those need OCR (not implemented here).
"""

import fitz  # PyMuPDF
from langchain_core.documents import Document


def extract_documents_from_bytes(pdf_bytes: bytes, source_name: str = "document.pdf") -> list:
    """
    Extract text per page as LangChain Document objects.
    
    Each Document has:
      - page_content: extracted text
      - metadata["source"]: PDF filename
      - metadata["page"]: 0-indexed page number
      - metadata["page_label"]: human-readable page number (1-indexed)

    Returns an empty list if the PDF has no extractable text
    (e.g. scanned/image-only PDF).
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    documents = []

    for page_num, page in enumerate(doc):
        text = page.get_text()
        if text.strip():
            documents.append(Document(
                page_content=text.strip(),
                metadata={
                    "page": page_num,            # 0-indexed
                    "page_label": page_num + 1,  # human-readable
                    "source": source_name        # which PDF this came from
                }
            ))

    doc.close()
    return documents


def extract_documents_from_path(pdf_path: str, source_name: str = None) -> list:
    """
    Same as above but reads from a file path instead of bytes.
    """
    if source_name is None:
        source_name = pdf_path.split("\\")[-1]  # extract filename from path

    doc = fitz.open(pdf_path)
    documents = []

    for page_num, page in enumerate(doc):
        text = page.get_text()
        if text.strip():
            documents.append(Document(
                page_content=text.strip(),
                metadata={
                    "page": page_num,
                    "page_label": page_num + 1,
                    "source": source_name
                }
            ))

    doc.close()
    return documents


def is_text_extractable(documents: list) -> bool:
    """
    Guard check — returns False if PDF produced zero text chunks,
    meaning it's likely a scanned image PDF with no text layer.
    """
    return len(documents) > 0


def check_page_has_images(pdf_bytes: bytes) -> list:
    """
    Scans PDF pages for images/drawings.
    Returns a list of page numbers (0-indexed) that contain visual elements.
    Used to decide which pages to send to Gemini Vision.
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    visual_pages = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        images = page.get_images(full=True)
        drawings = page.get_drawings()
        if len(images) > 0 or len(drawings) > 0:
            visual_pages.append(page_num)

    doc.close()
    return visual_pages


def render_page_as_image(pdf_bytes: bytes, page_num: int, zoom: float = 2.0) -> bytes:
    """
    Renders a single PDF page as a PNG image bytes.
    Used for sending to Gemini Vision for analysis.
    
    Args:
        pdf_bytes: Raw PDF file bytes
        page_num: 0-indexed page number
        zoom: Resolution multiplier (2.0 = 2x = sharper)
    
    Returns:
        PNG image bytes
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    page = doc[page_num]
    matrix = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=matrix)
    img_bytes = pix.tobytes("png")
    doc.close()
    return img_bytes
