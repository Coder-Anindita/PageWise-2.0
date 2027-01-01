"""
exceptions.py — Clear messages for when OpenAI or Qdrant is down.

Both run on the internet, so sometimes they can't be reached. That is not a bug in our code,
so the user should see "try again in a minute" and not "500 Internal Server Error".

Used in two places:
    main.py         -> normal endpoints: sends the message with error code 503
    routes/chat.py  -> streaming: sends the message as the last piece of text

Usage:
    from app.core.exceptions import SERVICE_ERRORS, get_service_message
"""

from openai import APIConnectionError, InternalServerError, RateLimitError
from qdrant_client.http.exceptions import ApiException

# ApiException        -> any Qdrant problem: no connection, or Qdrant answered with an error
# APIConnectionError  -> OpenAI can't be reached, or took too long
# InternalServerError -> OpenAI answered, but something broke on their side
# RateLimitError      -> too many requests, or there is no credit left on the OpenAI account
SERVICE_ERRORS = (ApiException, APIConnectionError, InternalServerError, RateLimitError)


def get_service_message(error: Exception) -> str:
    """
    Turn one of the SERVICE_ERRORS into a message for the user.

    Example:
        input:  a Qdrant connection error
        output: "The document search is not reachable right now. Please try again in a minute."
    """
    if isinstance(error, ApiException):
        return "The document search is not reachable right now. Please try again in a minute."
    return "The AI service is not reachable right now. Please try again in a minute."
