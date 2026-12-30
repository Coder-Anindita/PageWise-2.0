"""
state.py — The data that travels through our LangGraph workflow.

What is the state?
    A shared notebook that every step (node) can read and write.
    It starts with just the question, and each step fills in its part:

        START     -> {"question": "How many sick days do I get?"}
        retrieve  -> adds "chunks"  (the 5 chunks found)
        generate  -> adds "answer"  ("You get 10 sick days... [leave_policy.pdf, page 3]")
        END       -> all three are filled in

Short-term memory adds two more keys:
    messages         -> the chat so far, so a follow-up question can be understood
    search_question  -> the follow-up written as a full question, used to search Qdrant

Usage:
    from app.graph.state import GraphState
"""

from typing import Annotated, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


# TypedDict = a normal Python dict, but we list which keys it has and their types.
# It's just a description for us (and our editor); Python does not check it at runtime.
class GraphState(TypedDict):
    question: str              # the user's question         (given at START)
    chunks: list[Document]     # the chunks the retriever found (filled by retrieve)
    answer: str                # the final cited answer        (filled by generate)

    # "Explain the second one." -> "Explain resource sharing in multithreading." (filled by rewrite)
    search_question: str

    # Normally, a new value REPLACES the old one in the state.
    # Annotated[..., add_messages] tells LangGraph to ADD new messages to the list instead:
    #     old: [question 1, answer 1]  +  new: [question 2, answer 2]  ->  all 4 messages
    messages: Annotated[list[AnyMessage], add_messages]


# ---------------------------------------------------------------------------
# Quick isolated test (no API calls, free)
# Run from the project root:   python -m app.graph.state
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from langgraph.graph import END, START, StateGraph

    # A tiny graph with one step that saves a question and an answer, like generate will do
    def save_messages(state):
        return {"answer": "new answer", "messages": [("human", "Question 2"), ("ai", "Answer 2")]}

    builder = StateGraph(GraphState)
    builder.add_node("save_messages", save_messages)
    builder.add_edge(START, "save_messages")
    builder.add_edge("save_messages", END)
    graph = builder.compile()

    # Start with an old answer and 2 old messages
    state = graph.invoke({
        "answer": "old answer",
        "messages": [("human", "Question 1"), ("ai", "Answer 1")],
    })
    texts = [message.content for message in state["messages"]]
    print("answer:  ", state["answer"])
    print("messages:", texts)

    assert state["answer"] == "new answer", "A normal key should be replaced"
    assert texts == ["Question 1", "Answer 1", "Question 2", "Answer 2"], "Messages should be added"
    print("State test passed.")
