"""
query_rewriter.py — Rewrite vague follow-up questions into standalone queries.

Problem: In a conversation, a user might ask "What does Figure 3 show?"
then follow up with "How does it compare to Figure 1?" — the word "it"
is meaningless to the retriever without the first question context.

Solution: Before retrieval, use the LLM to rewrite the latest question
into a standalone query using conversation history.

🔧 EDIT MARKER:
  - Uses Groq for rewriting (fast, cheap). Falls back to original question on error.
  - HISTORY_TURNS: How many past exchanges to include for context
"""

import logging
from app.llm.prompts import build_rewrite_prompt
from app.llm.groq_client import get_groq_client
from app import session

logger = logging.getLogger(__name__)

# 🔧 Edit if Groq model for rewriting should differ from answer model
REWRITE_MODEL = "llama-3.3-70b-versatile"


def rewrite_query(question: str) -> str:
    """
    Rewrites a vague follow-up question into a standalone query.
    If no conversation history exists, returns the question unchanged.

    Args:
        question: The user's latest question (may be vague)

    Returns:
        Standalone query string suitable for retrieval
    """
    # No history → nothing to rewrite
    if not session.conversation_history:
        return question

    # Format recent history (last 2 exchanges)
    history_lines = []
    for msg in session.conversation_history[-4:]:  # last 2 user + 2 assistant
        role = "User" if msg["role"] == "user" else "Assistant"
        history_lines.append(f"{role}: {msg['content']}")
    history_str = "\n".join(history_lines)

    # Build and send rewrite prompt
    rewrite_prompt = build_rewrite_prompt(history_str, question)

    try:
        client = get_groq_client()
        response = client.chat.completions.create(
            model=REWRITE_MODEL,
            messages=[{"role": "user", "content": rewrite_prompt}],
            temperature=0.1,
            max_tokens=256,
        )
        rewritten = response.choices[0].message.content.strip()

        # Sanity check — don't return empty or absurdly long rewrites
        if rewritten and len(rewritten) < 500 and rewritten != question:
            logger.info(f"Query rewritten: '{question}' → '{rewritten}'")
            return rewritten

    except Exception as e:
        logger.warning(f"Query rewriting failed: {e}")

    # Fallback — return original question
    return question
