"""
chat.py — POST /chat: ask a question about the uploaded documents.

    POST /chat   {"question": "How many sick days do I get?"}
             ->  {"answer": "You get 10 days of paid sick leave per year. [leave_policy.pdf, page 3]"}

All the real work happens in the LangGraph workflow (app/graph/workflow.py).
This route only receives the question, calls ask(), and sends the answer back.

Usage (in main.py):
    from app.api.routes import chat
    app.include_router(chat.router)
"""

from fastapi import APIRouter

from app.graph.workflow import ask
from app.schemas.chat import ChatRequest, ChatResponse

router = APIRouter(tags=["chat"])


# response_model=ChatResponse -> FastAPI checks our reply has that shape and shows it on /docs.
#
# This is a plain "def", not "async def". FastAPI runs plain def routes in a background
# thread, so a slow OpenAI/Qdrant call doesn't freeze the server for other users.
@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """
    Example:
        input:  {"question": "How many sick days do I get?"}
        output: {"answer": "You get 10 days of paid sick leave per year. [leave_policy.pdf, page 3]"}
    """
    answer = ask(request.question)
    return ChatResponse(answer=answer)
