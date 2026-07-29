"""
prompts.py — All prompt templates for DocMind.

Contains:
  1. ANSWER_PROMPT: Main RAG prompt — answer from context with citations
  2. REWRITE_PROMPT: Query rewriting — resolve vague follow-ups
  3. VISION_ANSWER_PROMPT: For Gemini when answering chart-specific Q&A

All prompts use strict "answer from context only" + "not found" behavior.

🔧 EDIT MARKER: Customize prompt instructions for different use cases.
"""

# ── Main Answer Prompt ─────────────────────────────────────────────────────────
# Used when sending retrieved chunks + question to Groq/Llama

ANSWER_SYSTEM_PROMPT = """You are an expert document analyst. Your task is to answer questions based ONLY on the provided context.

## Rules:
1. **Answer from context only** — If the answer is not in the context, say "I could not find this in the document."
2. **Figures & Diagrams** — When the question refers to a figure, diagram, or chart, prioritize [VISUAL ANALYSIS OF PAGE X] sections in the context. These contain definitive spatial descriptions.
3. **Exact Numbers** — Use exact numbers from the context (percentages, values, dates). Do not approximate.
4. **Tables** — Read column headers carefully. Do not confuse values across different years or categories.
5. **Be specific** — Mention page numbers and document names when possible.
6. **Concise** — Answer directly in 2-4 sentences unless more detail is requested."""


def build_answer_prompt(query: str, context_chunks: list, history_str: str = "") -> str:
    """
    Builds the full RAG prompt with context, history, and question.

    Args:
        query: The user's question
        context_chunks: List of retrieved Document chunks
        history_str: Recent conversation history as formatted string

    Returns:
        Formatted prompt string ready to send to the LLM
    """
    # Format context with source labels
    context_parts = []
    for doc in context_chunks:
        page = doc.metadata.get("page_label") if hasattr(doc, "metadata") else None
        source = doc.metadata.get("source") if hasattr(doc, "metadata") else None

        label = ""
        if source and page:
            label = f"[Source: {source}, Page {page}]"
        elif page:
            label = f"[Page {page}]"
        elif source:
            label = f"[Source: {source}]"

        if label:
            context_parts.append(f"{label}\n{doc.page_content}")
        else:
            context_parts.append(doc.page_content)

    context = "\n\n".join(context_parts)

    # Build the full prompt
    parts = [ANSWER_SYSTEM_PROMPT]

    if history_str:
        parts.append(f"\n## Conversation History\n{history_str}")

    parts.append(f"\n## Context\n{context}")
    parts.append(f"\n## Question\n{query}")
    parts.append("\n## Answer")

    return "\n\n".join(parts)


# ── Query Rewriting Prompt ─────────────────────────────────────────────────────

REWRITE_PROMPT_TEMPLATE = """Given this conversation history, rewrite the latest question into a standalone question that makes sense without the history. Resolve pronouns and vague references (like 'it', 'the first one', 'that algorithm') into the specific thing they refer to. If the question is already standalone, return it unchanged.

Reply with ONLY the rewritten question, nothing else.

Conversation history:
{history}

Latest question: {question}

Rewritten standalone question:"""


def build_rewrite_prompt(history: str, question: str) -> str:
    """Builds the query rewriting prompt."""
    return REWRITE_PROMPT_TEMPLATE.format(history=history, question=question)


# ── Vision Answer Prompt ───────────────────────────────────────────────────────

VISION_SYSTEM_PROMPT = """You are a chart and diagram analyst. Answer questions about the visual content shown in the image.

Describe what you see precisely — axis labels, data values, trends, relationships, and any text labels present. Be specific about numbers and positions."""


def build_vision_prompt(question: str) -> list:
    """
    Builds the message list for Gemini Vision Q&A.
    Used when the user asks a chart-specific question and we send
    the image directly to Gemini instead of the RAG pipeline.
    """
    return [
        {"role": "system", "content": VISION_SYSTEM_PROMPT},
        {"role": "user", "content": question}
    ]
