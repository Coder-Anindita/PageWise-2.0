"""
question_rewriter.py — Turn a follow-up into a full question, so the search works.

Why do we need this?
    Qdrant only sees the text we search with. It never sees the chat.

        "Explain the second one."                      -> finds the wrong pages
        "Explain resource sharing in multithreading."  -> finds the right page

    So before searching, we ask the LLM to write the follow-up as a full question.

Usage:
    from app.generation.question_rewriter import rewrite_question
    full_question = rewrite_question("Explain the second one.", history)
"""

from langchain_core.messages import AnyMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from app.generation.llm import llm

REWRITE_MESSAGE = """You prepare questions for a document search. The search cannot see the chat.

Rewrite the user's last message as one full question that makes sense without the chat.
- Replace words like "it", "that" or "the second one" with the actual name of the thing.
  Example: the last answer lists "1. Paging  2. Segmentation", and the user says "explain the second one".
    Right: "Explain segmentation."
    Wrong: "Explain the second one in the list."   (the search cannot see the list)
- If the message already makes sense without the chat, copy it word for word.
  Keep "I" and "my" as they are: "How many sick days do I get?" stays exactly the same.
- If the message is only a greeting, a thank you or a reaction, copy it word for word.
  Never turn it into a question.
  Examples: "hi" -> "hi"    "thanks" -> "thanks"    "ok got it" -> "ok got it"
- Do NOT answer the question. Do NOT add new topics.
- Reply with the rewritten or copied message only."""

rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", REWRITE_MESSAGE),
    MessagesPlaceholder("history"),
    ("human", "Last message: {question}\n\nRewritten or copied message:"),
])

# The same kind of chain as in answer_generator.py: prompt -> llm -> plain text
rewrite_chain = rewrite_prompt | llm | StrOutputParser()


def rewrite_question(question: str, history: list[AnyMessage]) -> str:
    """
    Example:
        input:  "Explain the second one.", [question and answer about multithreading benefits]
        output: "Explain resource sharing as a benefit of multithreading."
    """
    return rewrite_chain.invoke({"history": history, "question": question})


# ---------------------------------------------------------------------------
# Quick isolated test (calls the OpenAI API; costs far less than $0.01)
# Run from the project root:   python -m app.generation.question_rewriter
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    history = [
        ("human", "What are the benefits of multithreading?"),
        ("ai", "1. Responsiveness\n2. Resource sharing\n3. Economy"),
    ]

    # Each test: (question, text we expect to see in the rewritten question)
    tests = [
        ("Explain the second one.", "resource sharing"),              # a follow-up -> made complete
        ("How many sick days do I get?", "how many sick days do i get"),  # new topic -> unchanged
        ("hi", "hi"),                                                 # not a question -> unchanged
        ("thanks", "thanks"),
        ("ok", "ok"),
    ]

    for question, expected in tests:
        rewritten = rewrite_question(question, history)
        print(f"{question}  ->  {rewritten}")
        assert expected in rewritten.lower(), f"Rewritten question should contain: {expected}"
        if question in ("hi", "thanks", "ok"):
            assert rewritten.lower() == question, "A greeting should not change"

    print("\nQuestion rewriter test passed.")
