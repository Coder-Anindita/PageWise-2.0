"""
chat.py — The shapes of the /chat request and response.

What is a schema?
    A Pydantic class that describes what JSON an endpoint accepts and returns.
    FastAPI uses it to:
        1. check incoming JSON (a missing "question" -> automatic 422 error)
        2. show the shapes on the /docs page

    Request  (what the user sends):   {"question": "How many sick days do I get?", "thread_id": "chat-1"}
    Response (what we send back):     {"answer": "You get 10 days... [leave_policy.pdf, page 3]"}

Usage:
    from app.schemas.chat import ChatRequest, ChatResponse
"""

from pydantic import BaseModel, ConfigDict, Field

from app.core.config import settings


class ChatRequest(BaseModel):
    # An empty question "" or a very long one is rejected with a 422 error
    question: str = Field(min_length=1, max_length=settings.MAX_QUESTION_LENGTH)

    # Which chat this question belongs to. The same id -> PageWise remembers the earlier messages.
    thread_id: str = Field(min_length=1)


class ChatResponse(BaseModel):
    answer: str


class ChatSummary(BaseModel):
    """One conversation in the sidebar."""
    id: str
    title: str


class ChatRename(BaseModel):
    """The new title of a conversation (PATCH /chats/{chat_id})."""
    model_config = ConfigDict(str_strip_whitespace=True)   # "  My title " -> "My title"

    title: str = Field(min_length=1, max_length=60)


class ChatMessage(BaseModel):
    """One message of a conversation."""
    id: str
    role: str       # "user" or "assistant"
    content: str


# ---------------------------------------------------------------------------
# Quick isolated test (no API calls, free)
# Run from the project root:   python -m app.schemas.chat
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from pydantic import ValidationError

    request = ChatRequest(question="How many sick days do I get?", thread_id="chat-1")
    print(request)

    # An empty question should be rejected
    try:
        ChatRequest(question="", thread_id="chat-1")
        raise AssertionError("An empty question was accepted")
    except ValidationError:
        print("Empty question rejected (good)")

    # So should a question that is too long
    try:
        ChatRequest(question="a" * (settings.MAX_QUESTION_LENGTH + 1), thread_id="chat-1")
        raise AssertionError("A question that is too long was accepted")
    except ValidationError:
        print("Too long question rejected (good)")

    # And a title with only spaces
    try:
        ChatRename(title="   ")
        raise AssertionError("An empty title was accepted")
    except ValidationError:
        print("Empty title rejected (good)")

    print("Chat schema test passed.")
