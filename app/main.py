"""
main.py — The FastAPI app: where the server starts.

It creates the app and adds our 4 groups of endpoints:
    GET  /health     -> is the server up?
    POST /documents  -> upload a file (also GET to list, DELETE to remove)
    POST /chat       -> ask a question
    GET  /chats      -> the saved conversations (also PATCH to rename, DELETE to remove)

Run the server from the project root:
    uvicorn app.main:app --reload

Then open http://127.0.0.1:8000/docs in your browser to try every endpoint by clicking.
(--reload restarts the server automatically when you save a file.)
"""

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.routes import chat, chats, documents, health
from app.core.exceptions import SERVICE_ERRORS, get_service_message

# Show our logger.info(...) messages (like "Saved 6 chunks...") in the terminal.
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(name)s: %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="PageWise", description="Upload documents and ask questions about them.")

# Add each group of endpoints to the app (like app.use(router) in Express)
app.include_router(health.router)
app.include_router(documents.router)
app.include_router(chat.router)
app.include_router(chats.router)


def service_is_down(request: Request, error: Exception) -> JSONResponse:
    """
    Runs when OpenAI or Qdrant fails inside any endpoint (like error middleware in Express).
    503 = "a service we need is not available, try again later".
    The user gets the clear message, and the real error is printed in this terminal.
    """
    logger.error("OpenAI or Qdrant failed: %r", error)
    return JSONResponse(status_code=503, content={"detail": get_service_message(error)})


# Tell FastAPI to call service_is_down() for each of these errors
for error_type in SERVICE_ERRORS:
    app.add_exception_handler(error_type, service_is_down)
