"""
answer_generator.py — Turn a question + retrieved chunks into a cited answer.

This is the "G" in RAG (Retrieval-Augmented Generation):
    retriever.py        -> finds the chunks           (Retrieval)
    answer_generator.py -> writes the answer from them (Generation)

The full flow:
    "How many sick days do I get?"
        -> retrieve()          -> 5 chunks
        -> format_context()    -> one block of text
        -> prompt | llm        -> "You get 10 sick days per year [leave_policy.pdf, page 3]."

Usage:
    from app.generation.answer_generator import generate_answer
    from app.retrieval.retriever import retrieve

    question = "How many sick days do I get?"
    answer = generate_answer(question, retrieve(question))
"""

from langchain_core.documents import Document
from langchain_core.messages import AnyMessage
from langchain_core.output_parsers import StrOutputParser

from app.generation.llm import llm
from app.generation.prompts import answer_prompt

# ---------------------------------------------------------------------------
# The chain: prompt -> llm -> plain text
# ---------------------------------------------------------------------------
#
# In LangChain, "|" connects steps: each step's output becomes the next step's input.
# (Like a pipe in the terminal: cat file | grep word)
#
#   answer_prompt      : {"context": ..., "question": ...} -> filled-in messages
#   llm                : messages                          -> AIMessage(content="You get 10 sick days...")
#   StrOutputParser()  : AIMessage                         -> "You get 10 sick days..."  (just the text)
#
# chain.invoke({...}) runs all three steps in order.
#
answer_chain = answer_prompt | llm | StrOutputParser()


def format_context(chunks: list[Document]) -> str:
    """
    Join the chunks' text into one block, with a blank line between chunks.

    Each chunk already starts with its source line, so the LLM can cite it.

    Example:
        input:  [Document(page_content="[leave_policy.pdf | page 3]\\nSick leave is 10 days..."),
                 Document(page_content="[onboarding_guide.md]\\nSlack is used for team chat...")]
        output: "[leave_policy.pdf | page 3]\\nSick leave is 10 days...\\n\\n[onboarding_guide.md]\\nSlack is used..."
    """
    return "\n\n".join(chunk.page_content for chunk in chunks)


def generate_answer(question: str, chunks: list[Document], history: list[AnyMessage] = []) -> str:
    """
    Ask the LLM to answer the question using only these chunks.

    history -> the earlier messages of this chat, so the LLM understands follow-ups.
               Empty for the first question.

    Example:
        input:  "How many sick days do I get?", [5 chunks from leave_policy.pdf]
        output: "You get 10 sick days per year [leave_policy.pdf, page 3]."
    """
    return answer_chain.invoke({
        "context": format_context(chunks),
        "history": history,
        "question": question,
    })


# ---------------------------------------------------------------------------
# Quick isolated test (uses Qdrant Cloud and the OpenAI API; costs far less than $0.01)
# Needs the sample files saved first:   python -m app.vectorstore.repository
# Run from the project root:            python -m app.generation.answer_generator
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from app.retrieval.retriever import retrieve

    # Each test: (question, text we expect to see in the answer)
    tests = [
        ("How many sick days do I get?", "leave_policy.pdf"),  # in the docs -> cites the file
        ("What is the capital of France?", "I don't know"),         # not in the docs -> says so
    ]

    for question, expected in tests:
        answer = generate_answer(question, retrieve(question))
        print(f"Question: {question}")
        print(f"Answer:   {answer}\n")
        assert expected in answer, f"Answer should contain: {expected}"

    print("All answer generator tests passed.")
