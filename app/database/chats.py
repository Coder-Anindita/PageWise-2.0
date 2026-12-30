"""
chats.py — The list of conversations, shown in the sidebar.

One row per conversation:
    id          -> the thread_id, e.g. "3f2b8c1e-..."
    title       -> the first question
    created_at  -> when it started
    updated_at  -> when the last question was asked (newest conversations come first)

The messages are NOT stored here. LangGraph already saves them under the same id
(see checkpointer.py), so we don't keep them twice.

Usage:
    from app.database.chats import save_chat, list_chats, rename_chat, delete_chat
"""

from app.database.checkpointer import checkpointer
from app.database.connection import pool

TITLE_LENGTH = 60

# Create our table. If it already exists, this changes nothing.
with pool.connection() as connection:
    connection.execute("""
        CREATE TABLE IF NOT EXISTS chats (
            id          TEXT PRIMARY KEY,
            title       TEXT NOT NULL,
            created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """)


def save_chat(chat_id: str, question: str) -> None:
    """
    Add the conversation to the list. We call this after every answer.

    First question  -> a new row, with the question as the title.
    Later questions -> the row exists already (ON CONFLICT), so only updated_at changes.

    The %s are filled in safely by psycopg. Never build SQL with f-strings:
    a user could type SQL into the question (SQL injection).
    """
    with pool.connection() as connection:
        connection.execute(
            """
            INSERT INTO chats (id, title) VALUES (%s, %s)
            ON CONFLICT (id) DO UPDATE SET updated_at = now()
            """,
            (chat_id, question[:TITLE_LENGTH]),
        )


def list_chats() -> list[dict]:
    """
    Example output:
        [{"id": "3f2b8c1e-...", "title": "What is a deadlock?"}, ...]   (newest first)
    """
    with pool.connection() as connection:
        return connection.execute("SELECT id, title FROM chats ORDER BY updated_at DESC").fetchall()


def rename_chat(chat_id: str, title: str) -> bool:
    """Change the title. Returns False if there is no such conversation."""
    with pool.connection() as connection:
        result = connection.execute("UPDATE chats SET title = %s WHERE id = %s", (title, chat_id))
        return result.rowcount > 0   # rowcount = how many rows were changed


def delete_chat(chat_id: str) -> bool:
    """
    Delete a conversation: its messages (LangGraph's tables) and its row in our table.
    Returns False if there is no such conversation.

    The messages go first. If something fails in between, the conversation is still
    in the sidebar, so the user can try again.
    """
    checkpointer.delete_thread(chat_id)
    with pool.connection() as connection:
        result = connection.execute("DELETE FROM chats WHERE id = %s", (chat_id,))
        return result.rowcount > 0


# ---------------------------------------------------------------------------
# Quick isolated test (uses Postgres, no OpenAI calls, free)
# Run from the project root:   python -m app.database.chats
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from uuid import uuid4

    chat_1 = f"test-{uuid4()}"
    chat_2 = f"test-{uuid4()}"

    save_chat(chat_1, "First question")
    save_chat(chat_2, "Another conversation")
    save_chat(chat_1, "Second question")   # same conversation again

    test_chats = [chat for chat in list_chats() if chat["id"] in (chat_1, chat_2)]
    print(test_chats)

    assert len(test_chats) == 2, "The same id should not create a second row"
    assert test_chats[0]["id"] == chat_1, "The last used conversation should come first"
    assert test_chats[0]["title"] == "First question", "The title should not change"

    assert rename_chat(chat_1, "New title")
    assert {"id": chat_1, "title": "New title"} in list_chats()
    assert not rename_chat("no-such-chat", "New title"), "An unknown id should give False"

    assert delete_chat(chat_1) and delete_chat(chat_2)   # this also cleans up
    assert not delete_chat(chat_1), "Deleting it again should give False"
    print("Chats test passed.")
