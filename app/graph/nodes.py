"""
nodes.py — The steps (nodes) of our LangGraph workflow.

What is a node?
    A plain function that:
        1. receives the current state (our shared notebook, see state.py)
        2. does one job
        3. returns ONLY the keys it changed

    LangGraph then adds those keys into the state for the next node.

Our three nodes just call the code we already built:
    rewrite_node  -> rewrite_question() (app/generation/question_rewriter.py)
    retrieve_node -> retrieve()         (app/retrieval/retriever.py)
    generate_node -> generate_answer()  (app/generation/answer_generator.py)

Usage:
    from app.graph.nodes import rewrite_node, retrieve_node, generate_node
"""

from langchain_core.messages import AIMessage, HumanMessage

from app.generation.answer_generator import generate_answer
from app.generation.question_rewriter import rewrite_question
from app.graph.state import GraphState
from app.retrieval.retriever import retrieve

# How many earlier messages the LLM sees (6 = the last 3 questions and answers).
# All messages stay saved in Postgres; this only keeps long chats cheap.
HISTORY_MESSAGES = 6


def rewrite_node(state: GraphState) -> dict:
    """
    Turn a follow-up into a full question, so Qdrant can find the right chunks.
    The first question of a chat has no history, so we use it as it is (no LLM call).

    Example:
        input:  {"question": "Explain the second one.", "messages": [2 earlier messages]}
        output: {"search_question": "Explain resource sharing in multithreading."}
    """
    history = state.get("messages", [])[-HISTORY_MESSAGES:]

    if not history:
        return {"search_question": state["question"]}
    return {"search_question": rewrite_question(state["question"], history)}


def retrieve_node(state: GraphState) -> dict:
    """
    Find the chunks that match the question.

    Example:
        input:  {"search_question": "How many sick days do I get?"}
        output: {"chunks": [5 chunks from leave_policy.pdf]}
    """
    chunks = retrieve(state["search_question"])
    return {"chunks": chunks}


def generate_node(state: GraphState) -> dict:
    """
    Write a cited answer from the question, the chunks and the earlier messages.
    Then add this question and answer to the chat's messages.

    Example:
        input:  {"question": "How many sick days do I get?", "chunks": [5 chunks], "messages": []}
        output: {"answer": "You get 10 days... [leave_policy.pdf, page 3]",
                 "messages": [the question, the answer]}
    """
    # A new chat has no messages yet, so we use an empty list
    history = state.get("messages", [])[-HISTORY_MESSAGES:]

    answer = generate_answer(state["question"], state["chunks"], history)

    return {
        "answer": answer,
        "messages": [HumanMessage(state["question"]), AIMessage(answer)],
    }


# ---------------------------------------------------------------------------
# Quick isolated test: run the nodes by hand, without the graph
# (uses Qdrant Cloud and the OpenAI API; costs far less than $0.01)
# Run from the project root:   python -m app.graph.nodes
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    state = {"question": "How many sick days do I get?"}

    # Step 1: rewrite -> we add its output into the state ourselves
    state.update(rewrite_node(state))
    print(f"After rewrite: {state['search_question']}")

    # Step 2: retrieve
    state.update(retrieve_node(state))
    print(f"After retrieve: {len(state['chunks'])} chunks")

    # Step 3: generate
    state.update(generate_node(state))
    print(f"After generate: {state['answer']}")

    assert len(state["chunks"]) > 0, "retrieve_node should find chunks"
    assert "leave_policy.pdf" in state["answer"], "Answer should cite leave_policy.pdf"
    print("\nNodes test passed.")
