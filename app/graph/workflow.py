"""
workflow.py — Connect the nodes into a LangGraph workflow.

Our graph:

    START -> rewrite -> retrieve -> generate -> END

    START     : the state starts as {"question": "..."}
    rewrite   : adds "search_question" (a follow-up written as a full question)
    retrieve  : adds "chunks"
    generate  : adds "answer"
    END       : the graph stops and returns the full state

START and END are built-in markers from LangGraph, not nodes we write.

Later, new steps slot in between, for example:
    START -> rewrite -> retrieve -> rerank -> generate -> END

Usage:
    from app.graph.workflow import ask, ask_stream
    answer = ask("How many sick days do I get?", "chat-1")              # the whole answer at once
    for piece in ask_stream("How many sick days do I get?", "chat-1"):  # the answer piece by piece
        print(piece, end="")

    "chat-1" is the thread_id: one id per chat. Same id -> remembers the earlier messages.
"""

from collections.abc import Iterator

from langchain_core.messages import AIMessageChunk
from langgraph.graph import END, START, StateGraph

from app.database.checkpointer import checkpointer
from app.graph.nodes import generate_node, retrieve_node, rewrite_node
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
#     checkpointer=...     -> save the state in Postgres, so each chat is remembered
#
builder = StateGraph(GraphState)

builder.add_node("rewrite", rewrite_node)
builder.add_node("retrieve", retrieve_node)
builder.add_node("generate", generate_node)

builder.add_edge(START, "rewrite")
builder.add_edge("rewrite", "retrieve")
builder.add_edge("retrieve", "generate")
builder.add_edge("generate", END)

graph = builder.compile(checkpointer=checkpointer)


def ask(question: str, thread_id: str) -> str:
    """
    Run the whole graph for one question and return the answer.

    graph.invoke() runs every step and returns the final state:
        {"question": "...", "chunks": [...], "answer": "..."}
    We only need the answer.

    thread_id tells LangGraph which chat this is. It loads that chat's earlier messages
    before the graph starts, and saves the new ones.

    durability="exit" -> save once, when the graph is finished. The default saves after every
    step, and each save is a slow trip to Neon (it made answers about 3 seconds slower).

    Example:
        input:  "How many sick days do I get?", "chat-1"
        output: "You get 10 days of paid sick leave per year. [leave_policy.pdf, page 3]"
    """
    config = {"configurable": {"thread_id": thread_id}}
    final_state = graph.invoke({"question": question}, config, durability="exit")
    return final_state["answer"]


def ask_stream(question: str, thread_id: str) -> Iterator[str]:
    """
    Same as ask(), but gives the answer piece by piece while gpt-4o is writing it.

    It runs the same graph with the same nodes. Only the way we read the result changes:
        graph.invoke(...)                         -> wait, then get the final state
        graph.stream(..., stream_mode="messages") -> get each small piece of LLM text right away

    LangGraph gives us (message, metadata) pairs. metadata["langgraph_node"] says which node
    the text came from. We only pass on text from "generate", so the rewritten question
    from "rewrite" doesn't show up in the answer.

    generate_node also saves two full messages (the question and the answer), and LangGraph can
    send those here too. The small pieces are AIMessageChunk objects, so we only keep those.

    "yield" hands over one piece and then continues from the same place for the next one.

    Example:
        input:  "How many sick days do I get?", "chat-1"
        output: "You", " get", " 10", " days", ...
    """
    config = {"configurable": {"thread_id": thread_id}}
    for message, metadata in graph.stream(
        {"question": question}, config, stream_mode="messages", durability="exit"
    ):
        is_piece = isinstance(message, AIMessageChunk)
        if metadata["langgraph_node"] == "generate" and is_piece and message.content:
            yield message.content


def get_messages(thread_id: str) -> list[dict]:
    """
    Load all saved messages of one chat. LangGraph gave each message its own id.

    Example output:
        [{"id": "a81c...", "role": "user", "content": "What is a deadlock?"},
         {"id": "77fe...", "role": "assistant", "content": "A deadlock is..."}]
    """
    state = graph.get_state({"configurable": {"thread_id": thread_id}}).values

    messages = []
    for message in state.get("messages", []):
        role = "user" if message.type == "human" else "assistant"
        messages.append({"id": message.id, "role": role, "content": message.content})
    return messages


# ---------------------------------------------------------------------------
# Quick end-to-end test (uses Qdrant Cloud and the OpenAI API; costs far less than $0.01)
# Needs the sample files saved first:   python -m app.vectorstore.repository
# Run from the project root:            python -m app.graph.workflow
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from uuid import uuid4

    from app.database.connection import pool

    # uuid4() makes a random id, so every test run starts with new, empty chats
    chat_1 = f"test-{uuid4()}"
    chat_2 = f"test-{uuid4()}"

    # Each test: (question, text we expect to see in the answer)
    tests = [
        ("How many sick days do I get?", "leave_policy.pdf"),  # in the docs -> cites the file
        ("What is the capital of France?", "I don't know"),   # not in the docs -> says so
    ]

    for question, expected in tests:
        answer = ask(question, chat_1)
        print(f"Question: {question}")
        print(f"Answer:   {answer}\n")
        assert expected in answer, f"Answer should contain: {expected}"

    # Streaming: the answer should arrive in many pieces, not in one block
    pieces = list(ask_stream("How many sick days do I get?", chat_2))
    print(f"Streamed in {len(pieces)} pieces: {''.join(pieces)}\n")
    assert len(pieces) > 1, "The answer should arrive in more than one piece"
    assert "".join(pieces).count("leave_policy.pdf") == 1, "The answer should appear only once"

    # Memory: chat_2 remembers its own question and answer, and not the ones from chat_1
    answer = ask("Say that again in simpler words.", chat_2)
    print(f"Follow-up: {answer}\n")
    assert "10" in answer, "The follow-up should use the earlier answer"

    messages = get_messages(chat_2)
    assert len(messages) == 4, "chat_2 should have 2 questions and 2 answers"
    assert len({message["id"] for message in messages}) == 4, "Every message needs its own id"
    assert get_messages(chat_2) == messages, "The ids should stay the same"

    # A follow-up must also SEARCH for the right thing, and still stream only the answer
    ask("What are the benefits of multithreading?", chat_1)
    answer = "".join(ask_stream("Explain the second one.", chat_1))
    state = graph.get_state({"configurable": {"thread_id": chat_1}}).values
    print(f"Searched for: {state['search_question']}")
    print(f"Follow-up:    {answer}\n")
    assert "sharing" in state["search_question"].lower(), "Should search for resource sharing"
    assert answer == state["answer"], "Only the answer should be streamed"
    assert "OS_Full_Notes.pdf" in answer, "The follow-up should cite the notes"

    # Clean up the test chats
    checkpointer.delete_thread(chat_1)
    checkpointer.delete_thread(chat_2)
    pool.close()

    print("All workflow tests passed.")
