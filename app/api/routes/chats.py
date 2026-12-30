"""
chats.py — Read, rename and delete the saved conversations (used by the sidebar).

    GET /chats                     ->  [{"id": "3f2b...", "title": "What is a deadlock?"}, ...]
    GET /chats/{chat_id}/messages  ->  [{"id": "a81c...", "role": "user", "content": "..."}, ...]
    PATCH  /chats/{chat_id}        ->  change the title: {"title": "Exam revision"}
    DELETE /chats/{chat_id}        ->  delete the conversation and its messages

There is no login yet, so everyone who can open the app can see and change all conversations.

Usage (in main.py):
    from app.api.routes import chats
    app.include_router(chats.router)
"""

from fastapi import APIRouter, HTTPException

from app.database.chats import delete_chat, list_chats, rename_chat
from app.graph.workflow import get_messages
from app.schemas.chat import ChatMessage, ChatRename, ChatSummary

router = APIRouter(tags=["chats"])


@router.get("/chats", response_model=list[ChatSummary])
def get_chats():
    """All conversations, newest first."""
    return list_chats()


@router.get("/chats/{chat_id}/messages", response_model=list[ChatMessage])
def get_chat_messages(chat_id: str):
    """All messages of one conversation, oldest first. An unknown id gives an empty list."""
    return get_messages(chat_id)


@router.patch("/chats/{chat_id}", response_model=ChatSummary)
def rename(chat_id: str, request: ChatRename):
    """Change the title of a conversation."""
    if not rename_chat(chat_id, request.title):
        raise HTTPException(status_code=404, detail="This conversation was not found.")
    return ChatSummary(id=chat_id, title=request.title)


# 204 = "it worked, and there is nothing to send back"
@router.delete("/chats/{chat_id}", status_code=204)
def delete(chat_id: str):
    """Delete a conversation and all its messages. This can't be undone."""
    if not delete_chat(chat_id):
        raise HTTPException(status_code=404, detail="This conversation was not found.")
