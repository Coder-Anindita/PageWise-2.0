"""
retriever.py — Find the chunks that best match a question.

What is a retriever?
    LangChain's standard "question in, chunks out" object.
    You give it a question, it gives back the most relevant chunks:

        "How many sick days do I get?"
            -> [chunk about sick leave, chunk about annual leave, ...]

    Behind the scenes it does exactly what search() in repository.py does:
        1. embed the question (turn it into 1536 numbers)
        2. ask Qdrant for the TOP_K closest chunks

Why not just call search() from repository.py?
    A retriever is the shape every LangChain/LangGraph part expects.
    Later, our graph and answer generator can use it directly.
    (search() is still useful for debugging, because it also returns scores.)

Usage:
    from app.retrieval.retriever import retrieve
    chunks = retrieve("How many sick days do I get?")
"""

import logging
import time

from langchain_core.documents import Document
from qdrant_client.http.exceptions import ResponseHandlingException

from app.core.config import settings
from app.vectorstore.repository import vector_store

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# The retriever: created once here, used everywhere
# ---------------------------------------------------------------------------
#
# as_retriever() turns our Qdrant vector store into a LangChain retriever.
# search_kwargs={"k": ...} = how many chunks to return per question (5 by default).
#
retriever = vector_store.as_retriever(search_kwargs={"k": settings.TOP_K})


def retrieve(question: str) -> list[Document]:
    """
    Return the chunks most relevant to the question, best match first.

    Each chunk has:
        .page_content -> the chunk's text
        .metadata     -> {"source": "leave_policy.pdf", "page": 3, "chunk_id": ..., ...}

    Example:
        input:  "How many sick days do I get?"
        output: [Document(page_content="[leave_policy.pdf | ... | page 3]\\nSick leave is ...",
                          metadata={"source": "leave_policy.pdf", "page": 3, ...}),
                 ...]   (5 chunks)

    The connection to Qdrant Cloud sometimes drops for a moment. Then we wait 1 second
    and try once more. If the second try fails too, the error goes to whoever called us.

    ResponseHandlingException is Qdrant's error for "I could not reach the server".
    Other errors (like a wrong API key) are not retried: trying again would not help.
    """
    try:
        return retriever.invoke(question)
    except ResponseHandlingException:
        logger.warning("Lost the connection to Qdrant. Trying once more...")
        time.sleep(1)
        return retriever.invoke(question)


# ---------------------------------------------------------------------------
# Quick isolated test (uses Qdrant Cloud and the OpenAI API; costs far less than $0.001)
# Needs the sample files saved first:   python -m app.vectorstore.repository
# Run from the project root:            python -m app.retrieval.retriever
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    questions = [
        ("How many sick days do I get?", "leave_policy.pdf"),
        ("How do I chat with my team?", "onboarding_guide.md"),
    ]

    for question, expected_source in questions:
        chunks = retrieve(question)

        print(f"Question: {question}")
        for chunk in chunks:
            print(f"  {chunk.metadata['chunk_id']} (page {chunk.metadata['page']})")

        assert len(chunks) == settings.TOP_K, f"Expected {settings.TOP_K} chunks"
        assert chunks[0].metadata["source"] == expected_source, f"Best match should come from {expected_source}"
        print()

    print("All retriever tests passed.")
