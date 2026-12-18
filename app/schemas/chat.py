"""
chat.py — The shapes of the /chat request and response.

What is a schema?
    A Pydantic class that describes what JSON an endpoint accepts and returns.
    FastAPI uses it to:
        1. check incoming JSON (a missing "question" -> automatic 422 error)
        2. show the shapes on the /docs page

    Request  (what the user sends):   {"question": "How many sick days do I get?"}
    Response (what we send back):     {"answer": "You get 10 days... [leave_policy.pdf, page 3]"}

Usage:
    from app.schemas.chat import ChatRequest, ChatResponse
"""

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    # min_length=1 -> an empty question "" is rejected with a 422 error
    question: str = Field(min_length=1)


class ChatResponse(BaseModel):
    answer: str


# ---------------------------------------------------------------------------
# Quick isolated test (no API calls, free)
# Run from the project root:   python -m app.schemas.chat
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from pydantic import ValidationError

    request = ChatRequest(question="How many sick days do I get?")
    print(request)

    # An empty question should be rejected
    try:
        ChatRequest(question="")
        raise AssertionError("An empty question was accepted")
    except ValidationError:
        print("Empty question rejected (good)")

    print("Chat schema test passed.")
