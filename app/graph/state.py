"""
state.py — The data that travels through our LangGraph workflow.

What is the state?
    A shared notebook that every step (node) can read and write.
    It starts with just the question, and each step fills in its part:

        START     -> {"question": "How many sick days do I get?"}
        retrieve  -> adds "chunks"  (the 5 chunks found)
        generate  -> adds "answer"  ("You get 10 sick days... [leave_policy.pdf, page 3]")
        END       -> all three are filled in

Usage:
    from app.graph.state import GraphState
"""

from typing import TypedDict

from langchain_core.documents import Document


# TypedDict = a normal Python dict, but we list which keys it has and their types.
# It's just a description for us (and our editor); Python does not check it at runtime.
class GraphState(TypedDict):
    question: str              # the user's question         (given at START)
    chunks: list[Document]     # the chunks the retriever found (filled by retrieve)
    answer: str                # the final cited answer        (filled by generate)


# ---------------------------------------------------------------------------
# Quick isolated test (no API calls, free)
# Run from the project root:   python -m app.graph.state
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    state: GraphState = {"question": "How many sick days do I get?", "chunks": [], "answer": ""}
    print(state)

    assert state["question"] == "How many sick days do I get?"
    print("State test passed.")
