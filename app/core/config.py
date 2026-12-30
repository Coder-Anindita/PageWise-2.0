"""
config.py — All app settings in one place.

Settings are read from the .env file (or real environment variables).
Every other file imports `settings` from here instead of reading .env itself.

Usage:
    from app.core.config import settings
    print(settings.LLM_MODEL)
"""

from dotenv import load_dotenv
from pydantic import Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

# Copy .env into real environment variables.
# LangSmith looks for its LANGSMITH_... settings there, not in our `settings` object.
load_dotenv()


class Settings(BaseSettings):
    # --- OpenAI ---
    # Field(min_length=1) = required AND not empty.
    # Without it, OPENAI_API_KEY= (empty) in .env would still pass, because "" is a valid str.
    OPENAI_API_KEY: str = Field(min_length=1)
    LLM_MODEL: str = "gpt-4o"
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    EMBEDDING_DIMENSIONS: int = 1536  # must match the embedding model's output size

    # --- Qdrant Cloud ---
    QDRANT_URL: str = Field(min_length=1)
    QDRANT_API_KEY: str = Field(min_length=1)
    QDRANT_COLLECTION: str = "pagewise_docs"

    # --- Postgres (Neon) ---
    DATABASE_URL: str = Field(min_length=1)

    # --- Chunking ---
    CHUNK_SIZE: int = 800      # characters per chunk
    CHUNK_OVERLAP: int = 150   # characters shared between neighbouring chunks

    # --- Retrieval ---
    TOP_K: int = 5             # how many chunks to fetch per question

    # --- Limits (ui/streamlit_app.py has the same two numbers) ---
    MAX_UPLOAD_MB: int = 20            # biggest file we accept
    MAX_QUESTION_LENGTH: int = 2000    # characters; a longer question costs more

    # Tell pydantic where to find the .env file.
    # extra="ignore": .env can also hold settings for OTHER tools (like DEEPEVAL_TELEMETRY_OPT_OUT).
    # Without this, pydantic would crash on any variable it doesn't know.
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


# One shared settings object for the whole app.
# If a required value (like OPENAI_API_KEY) is missing or empty, we print a clear
# message and stop, so the app fails at startup instead of halfway through a request.
try:
    settings = Settings()
except ValidationError as error:
    print("Config error: please fix these values in your .env file\n")
    print(error)
    raise SystemExit(1)  # stop the app here


# ---------------------------------------------------------------------------
# Quick isolated test
# Run from the project root:   python -m app.core.config
# ---------------------------------------------------------------------------
if __name__ == "__main__":

    def hide(secret: str) -> str:
        """Show only the last 4 characters of a secret."""
        return "****" + secret[-4:]

    print("Settings loaded successfully:\n")
    print("OPENAI_API_KEY      :", hide(settings.OPENAI_API_KEY))
    print("LLM_MODEL           :", settings.LLM_MODEL)
    print("EMBEDDING_MODEL     :", settings.EMBEDDING_MODEL)
    print("EMBEDDING_DIMENSIONS:", settings.EMBEDDING_DIMENSIONS)
    print("QDRANT_URL          :", settings.QDRANT_URL)
    print("QDRANT_API_KEY      :", hide(settings.QDRANT_API_KEY))
    print("QDRANT_COLLECTION   :", settings.QDRANT_COLLECTION)
    print("DATABASE_URL        : (set, hidden because it contains the password)")
    print("CHUNK_SIZE          :", settings.CHUNK_SIZE)
    print("CHUNK_OVERLAP       :", settings.CHUNK_OVERLAP)
    print("TOP_K               :", settings.TOP_K)

    # Simple sanity checks
    assert settings.CHUNK_OVERLAP < settings.CHUNK_SIZE, "Overlap must be smaller than chunk size"
    assert settings.TOP_K > 0, "TOP_K must be at least 1"

    print("\nAll checks passed.")
