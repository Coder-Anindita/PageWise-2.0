"""
checkpointer.py — Short-term memory: saves each chat in Postgres.

What is a checkpointer?
    LangGraph's "save game". While the graph runs, it saves the state in the database
    under a thread_id (one id per chat). When the next question comes in with the
    same thread_id, LangGraph loads that state first, so the earlier messages are there.

        thread "chat-1" -> its own messages
        thread "chat-2" -> its own messages (knows nothing about chat-1)

Usage:
    from app.database.checkpointer import checkpointer
    graph = builder.compile(checkpointer=checkpointer)
"""

from langgraph.checkpoint.postgres import PostgresSaver

from app.database.connection import pool

checkpointer = PostgresSaver(pool)

# Create LangGraph's memory tables. If they already exist, this changes nothing.
checkpointer.setup()


# ---------------------------------------------------------------------------
# Quick isolated test (uses Postgres, no OpenAI calls, free)
# Run it TWICE to see that the memory survives a restart:
#     python -m app.database.checkpointer          -> saves a message
#     python -m app.database.checkpointer          -> finds it again, then deletes it
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from langgraph.graph import END, START, MessagesState, StateGraph

    # A tiny graph with one step that does nothing. We only want to test the saving.
    def do_nothing(state):
        return {}

    builder = StateGraph(MessagesState)
    builder.add_node("do_nothing", do_nothing)
    builder.add_edge(START, "do_nothing")
    builder.add_edge("do_nothing", END)
    graph = builder.compile(checkpointer=checkpointer)

    config = {"configurable": {"thread_id": "checkpointer-test"}}
    messages = graph.get_state(config).values.get("messages", [])

    if not messages:
        graph.invoke({"messages": [("human", "Remember me!")]}, config)
        print("First run: message saved. Run this test again to check it is still there.")
    else:
        print(f"Second run: found the saved message: {messages[0].content}")
        assert messages[0].content == "Remember me!"

        # A different thread must not see it
        other = {"configurable": {"thread_id": "another-chat"}}
        assert graph.get_state(other).values == {}, "Threads should not share messages"

        checkpointer.delete_thread("checkpointer-test")   # clean up
        print("Checkpointer test passed.")

    pool.close()
