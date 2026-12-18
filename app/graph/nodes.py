"""
nodes.py — The steps (nodes) of our LangGraph workflow.

What is a node?
    A plain function that:
        1. receives the current state (our shared notebook, see state.py)
        2. does one job
        3. returns ONLY the keys it changed

    LangGraph then adds those keys into the state for the next node.

Our two nodes just call the code we already built:
    retrieve_node -> retrieve()         (app/retrieval/retriever.py)
    generate_node -> generate_answer()  (app/generation/answer_generator.py)

Usage:
    from app.graph.nodes import retrieve_node, generate_node
"""

from app.generation.answer_generator import generate_answer
from app.graph.state import GraphState
from app.retrieval.retriever import retrieve


def retrieve_node(state: GraphState) -> dict:
    """
    Find the chunks that match the question.

    Example:
        input:  {"question": "How many sick days do I get?"}
        output: {"chunks": [5 chunks from leave_policy.pdf]}
    """
    chunks = retrieve(state["question"])
    return {"chunks": chunks}


def generate_node(state: GraphState) -> dict:
    """
    Write a cited answer from the question and the chunks.

    Example:
        input:  {"question": "How many sick days do I get?", "chunks": [5 chunks]}
        output: {"answer": "You get 10 days of paid sick leave per year. [leave_policy.pdf, page 3]"}
    """
    answer = generate_answer(state["question"], state["chunks"])
    return {"answer": answer}


# ---------------------------------------------------------------------------
# Quick isolated test: run the two nodes by hand, without the graph
# (uses Qdrant Cloud and the OpenAI API; costs far less than $0.01)
# Run from the project root:   python -m app.graph.nodes
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    state = {"question": "How many sick days do I get?"}

    # Step 1: retrieve -> we add its output into the state ourselves
    state.update(retrieve_node(state))
    print(f"After retrieve: {len(state['chunks'])} chunks")

    # Step 2: generate
    state.update(generate_node(state))
    print(f"After generate: {state['answer']}")

    assert len(state["chunks"]) > 0, "retrieve_node should find chunks"
    assert "leave_policy.pdf" in state["answer"], "Answer should cite leave_policy.pdf"
    print("\nNodes test passed.")
