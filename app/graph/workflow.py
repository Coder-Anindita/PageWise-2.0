"""
workflow.py — Connect the nodes into a LangGraph workflow.

Our graph:

    START -> retrieve -> generate -> END

    START     : the state starts as {"question": "..."}
    retrieve  : adds "chunks"
    generate  : adds "answer"
    END       : the graph stops and returns the full state

START and END are built-in markers from LangGraph, not nodes we write.

Later, new steps slot in between, for example:
    START -> retrieve -> rerank -> generate -> END

Usage:
    from app.graph.workflow import ask
    answer = ask("How many sick days do I get?")
"""

from langgraph.graph import END, START, StateGraph

from app.graph.nodes import generate_node, retrieve_node
from app.graph.state import GraphState

# ---------------------------------------------------------------------------
# Build the graph
# ---------------------------------------------------------------------------
#
# StateGraph(GraphState) -> an empty graph that passes a GraphState between nodes.
#
# add_node(name, function) -> add a step
# add_edge(a, b)           -> after step a finishes, run step b
# compile()                -> check the graph and make it runnable
#
builder = StateGraph(GraphState)

builder.add_node("retrieve", retrieve_node)
builder.add_node("generate", generate_node)

builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "generate")
builder.add_edge("generate", END)

graph = builder.compile()


def ask(question: str) -> str:
    """
    Run the whole graph for one question and return the answer.

    graph.invoke() runs every step and returns the final state:
        {"question": "...", "chunks": [...], "answer": "..."}
    We only need the answer.

    Example:
        input:  "How many sick days do I get?"
        output: "You get 10 days of paid sick leave per year. [leave_policy.pdf, page 3]"
    """
    final_state = graph.invoke({"question": question})
    return final_state["answer"]


# ---------------------------------------------------------------------------
# Quick end-to-end test (uses Qdrant Cloud and the OpenAI API; costs far less than $0.01)
# Needs the sample files saved first:   python -m app.vectorstore.repository
# Run from the project root:            python -m app.graph.workflow
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Each test: (question, text we expect to see in the answer)
    tests = [
        ("How many sick days do I get?", "leave_policy.pdf"),  # in the docs -> cites the file
        ("What is the CEO's salary?", "I don't know"),         # not in the docs -> says so
    ]

    for question, expected in tests:
        answer = ask(question)
        print(f"Question: {question}")
        print(f"Answer:   {answer}\n")
        assert expected in answer, f"Answer should contain: {expected}"

    print("All workflow tests passed.")
