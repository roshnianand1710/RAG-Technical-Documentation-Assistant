"""
qa.py — Question answering with retrieved context.

This is the final step of the RAG pipeline. It:
  1. Takes a user question
  2. Retrieves relevant chunks via retrieval.py
  3. Builds a prompt containing the question + context
  4. Calls the LLM via OpenRouter
  5. Returns the answer with source citations

Why do we inject context into the prompt?
  Without context, the LLM answers from its training data —
  which may be outdated or wrong. By injecting retrieved chunks,
  we ground the LLM's answer in YOUR documents.

Pipeline position: FIFTH (final)
  question → retrieve → [qa.py] → answer + citations
"""

import openai
from typing import List
from app.models import RetrievedChunk
from app.retrieval import search_with_threshold
from app.schemas import AskResponse, CitationSchema
from app.utils import format_context_block, format_citation
from app.config import settings


# ---------------------------------------------------------------------------
# OpenRouter client — built once, reused
# ---------------------------------------------------------------------------

def get_openrouter_client() -> openai.OpenAI:
    """
    Create and return an OpenAI client pointed at OpenRouter.

    OpenRouter uses the same API format as OpenAI, so we use
    the openai library but point it at a different base URL.

    Returns:
        An openai.OpenAI client configured for OpenRouter.
    """

    return openai.OpenAI(
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
        timeout=90.0,
        max_retries=2,
    )


# ---------------------------------------------------------------------------
# Insufficient-context response (no citations when this is returned)
# ---------------------------------------------------------------------------

INSUFFICIENT_ANSWER = (
    "I could not find sufficient information in the provided "
    "documentation to answer this question."
)


def is_insufficient_answer(text: str) -> bool:
    """True when the model declined to answer from the retrieved context."""
    return "could not find sufficient information" in text.lower()


# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a precise technical documentation assistant.

Your job is to answer questions using ONLY the documentation provided to you.

Rules you must follow:
1. Answer ONLY from the provided documentation context below.
2. If the context does not contain enough information to answer, say exactly:
   "I could not find sufficient information in the provided documentation to answer this question."
3. Do not make up facts, guess, or use knowledge outside the provided context.
4. Be concise and direct. Prefer short clear answers over long vague ones.
5. When referencing information, mention which document it came from.
6. If the question is unclear, say so and ask for clarification.
"""

def build_prompt(question: str, context: str) -> str:
    """
    Build the user message that combines question + retrieved context.

    We put the context first so the LLM reads the documentation
    before seeing the question. This improves answer quality.

    Args:
        question: The user's question.
        context:  Formatted string of retrieved documentation chunks.

    Returns:
        The complete user message to send to the LLM.
    """

    return f"""Here is the relevant documentation:

---
{context}
---

Based only on the documentation above, please answer this question:

{question}"""


# ---------------------------------------------------------------------------
# Main QA function
# ---------------------------------------------------------------------------

def answer_question(
    question: str,
    top_k: int = None,
    source_files: list[str] | None = None,
) -> AskResponse:
    """
    Answer a question using the RAG pipeline.

    Full flow:
      1. Retrieve relevant chunks for the question
      2. If no relevant chunks found, return an "insufficient context" answer
      3. Format chunks into a context block
      4. Send question + context to the LLM
      5. Build and return AskResponse with answer + citations

    Args:
        question: The user's question as a plain string.
        top_k:    How many chunks to retrieve. Uses settings default if None.

    Returns:
        AskResponse with answer, citations, and metadata.

    Raises:
        ValueError: If the question is empty.
        Exception:  If the OpenRouter API call fails.

    Example:
        response = answer_question("What is FastAPI?")
        print(response.answer)
        print(response.citations)
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if top_k is None:
        top_k = settings.top_k_results

    # ------------------------------------------------------------------
    # Step 1: Retrieve relevant chunks
    # ------------------------------------------------------------------
    print(f"\n[QA] Question: {question[:80]}")
    print("[QA] Retrieving relevant chunks...")

    retrieved_chunks: List[RetrievedChunk] = search_with_threshold(
        query=question,
        top_k=top_k,
        source_files=source_files,
    )

    # ------------------------------------------------------------------
    # Step 2: Handle case where no relevant chunks were found
    # ------------------------------------------------------------------
    if not retrieved_chunks:
        print("[QA] No relevant chunks found — returning insufficient context response.")
        return AskResponse(
            answer=INSUFFICIENT_ANSWER,
            citations=[],
            model_used=settings.openrouter_chat_model,
            chunks_retrieved=0,
        )

    # ------------------------------------------------------------------
    # Step 3: Format context block for the prompt
    # ------------------------------------------------------------------
    context = format_context_block(retrieved_chunks)

    prompt = build_prompt(question, context)

    # ------------------------------------------------------------------
    # Step 4: Call the LLM via OpenRouter
    # ------------------------------------------------------------------
    print(f"[QA] Calling LLM ({settings.openrouter_chat_model})...")

    client = get_openrouter_client()

    try:
        response = client.chat.completions.create(
            model=settings.openrouter_chat_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": prompt},
            ],
            temperature=0.1,
            max_tokens=1024,
        )
    except openai.APITimeoutError:
        raise TimeoutError(
            "The language model took too long to respond. "
            "Please try again in a moment."
        ) from None

    answer_text = response.choices[0].message.content.strip()
    print(f"[QA] ✓ Answer received ({len(answer_text)} characters)")

    # ------------------------------------------------------------------
    # Step 5: Build citations (only when we actually answered from context)
    # ------------------------------------------------------------------
    citations = []
    if is_insufficient_answer(answer_text):
        answer_text = INSUFFICIENT_ANSWER
        print("[QA] Insufficient context — omitting source citations.")
    else:
        for i, rc in enumerate(retrieved_chunks, start=1):
            citation = CitationSchema(
                source_file=rc.chunk.source_file,
                chunk_index=rc.chunk.chunk_index,
                excerpt=rc.chunk.text[:150].strip() + (
                    "..." if len(rc.chunk.text) > 150 else ""
                ),
                score=round(rc.score, 4),
            )
            citations.append(citation)

            # Also print citation to terminal for debugging
            print(f"  {format_citation(rc, i)}")

    # ------------------------------------------------------------------
    # Step 6: Return structured response
    # ------------------------------------------------------------------
    return AskResponse(
        answer=answer_text,
        citations=citations,
        model_used=settings.openrouter_chat_model,
        chunks_retrieved=len(retrieved_chunks),
    )