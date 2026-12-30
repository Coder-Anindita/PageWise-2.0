"""
chats.py — Read the saved conversations (used by the sidebar).

    GET /chats                     ->  [{"id": "3f2b...", "title": "What is a deadlock?"}, ...]
    GET /chats/{chat_id}/messages  ->  [{"id": "a81c...", "role": "user", "content": "..."}, ...]

There is no login yet, so everyone who can open the app sees all conversations.

Usage (in main.py):
    from app.api.routes import chats
    app.include_router(chats.router)
"""

from fastapi import APIRouter

from app.database.chats import list_chats
from app.graph.workflow import get_messages
from app.schemas.chat import ChatMessage, ChatSummary

router = APIRouter(tags=["chats"])


@router.get("/chats", response_model=list[ChatSummary])
def get_chats():
    """All conversations, newest first."""
    return list_chats()


@router.get("/chats/{chat_id}/messages", response_model=list[ChatMessage])
def get_chat_messages(chat_id: str):
    """All messages of one conversation, oldest first. An unknown id gives an empty list."""
    return get_messages(chat_id)
