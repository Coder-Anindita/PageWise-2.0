"""
chat.py — Ask a question about the uploaded documents.

Two endpoints, same question, same answer:
    POST /chat         -> waits, then sends the whole answer as JSON (used by our evals)
    POST /chat/stream  -> sends the answer as plain text while it is being written (used by the UI)

    POST /chat   {"question": "How many sick days do I get?", "thread_id": "chat-1"}
             ->  {"answer": "You get 10 days of paid sick leave per year. [leave_policy.pdf, page 3]"}

All the real work happens in the LangGraph workflow (app/graph/workflow.py).
These routes only receive the question, call ask() or ask_stream(), and send the answer back.

Usage (in main.py):
    from app.api.routes import chat
    app.include_router(chat.router)
"""

import logging
from collections.abc import Iterator

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.core.exceptions import SERVICE_ERRORS, get_service_message
from app.database.chats import save_chat
from app.graph.workflow import ask, ask_stream
from app.schemas.chat import ChatRequest, ChatResponse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])


# response_model=ChatResponse -> FastAPI checks our reply has that shape and shows it on /docs.
#
# This is a plain "def", not "async def". FastAPI runs plain def routes in a background
# thread, so a slow OpenAI/Qdrant call doesn't freeze the server for other users.
@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """
    Example:
        input:  {"question": "How many sick days do I get?", "thread_id": "chat-1"}
        output: {"answer": "You get 10 days of paid sick leave per year. [leave_policy.pdf, page 3]"}
    """
    answer = ask(request.question, request.thread_id)
    return ChatResponse(answer=answer)


def stream_and_save(question: str, thread_id: str) -> Iterator[str]:
    """
    Stream the answer, then add the conversation to the sidebar list.
    If the answer fails, we never reach save_chat(), so no empty conversation is listed.

    If OpenAI or Qdrant is down, we send a clear message as the last piece of text.
    The "\n\n" puts it on its own line, in case part of the answer was already sent.
    """
    try:
        yield from ask_stream(question, thread_id)   # pass on every piece
    except SERVICE_ERRORS as error:
        logger.error("OpenAI or Qdrant failed: %r", error)
        yield f"\n\n⚠️ {get_service_message(error)}"
        return
    save_chat(thread_id, question)


@router.post("/chat/stream")
def chat_stream(request: ChatRequest) -> StreamingResponse:
    """
    StreamingResponse sends each piece to the browser as soon as ask_stream() yields it.

    Example:
        input:  {"question": "How many sick days do I get?", "thread_id": "chat-1"}
        output: plain text that grows: "You" -> "You get" -> "You get 10 days" -> ...

    The "200 OK" is sent before the answer starts. So if something breaks after that, we can't
    change it to an error code any more. If OpenAI or Qdrant is down, stream_and_save() sends a
    message as text. For any other error the connection closes early, and the UI shows a message.
    """
    return StreamingResponse(stream_and_save(request.question, request.thread_id), media_type="text/plain")
