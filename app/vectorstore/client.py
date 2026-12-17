"""
client.py — The connection to our vector database, Qdrant Cloud.

What is a vector database?
    A database built to store embeddings and quickly find the ones closest to a
    given embedding. Like MongoDB, but instead of "find where name = 'x'" you ask
    "find the 5 vectors most similar to this one".

    Qdrant words, compared with MongoDB:
        collection -> like a MongoDB collection: one "table" of stored items
        point      -> like a MongoDB document: one stored item. For us, one chunk:
                          id       -> a unique id
                          vector   -> the chunk's embedding (1536 numbers)
                          payload  -> extra JSON data: the chunk's text and metadata

This file only creates the connection. Creating the collection, saving and searching
are in repository.py.

Usage:
    from app.vectorstore.client import qdrant_client
"""

from qdrant_client import QdrantClient

from app.core.config import settings

# One connection for the whole app, created once when this file is loaded.
# Creating it does NOT contact the server yet; the first real request does.
qdrant_client = QdrantClient(
    url=settings.QDRANT_URL,          # your cluster URL from the Qdrant Cloud dashboard
    api_key=settings.QDRANT_API_KEY,  # an API key created in the Qdrant Cloud dashboard
    # How many seconds to wait for an answer. The default (5) is too short for
    # free cloud clusters, which are sometimes slow, especially when saving.
    timeout=60,
    # Our client is 1.15 (langchain-qdrant does not allow newer yet), the cloud server is 1.20.
    # Qdrant warns when versions are this far apart. We only use basic features
    # (create collection, save, search, count) that work the same in both, so we turn the check off.
    check_compatibility=False,
)


# ---------------------------------------------------------------------------
# Quick isolated test: can we reach Qdrant Cloud?
# Run from the project root:   python -m app.vectorstore.client
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"Connecting to {settings.QDRANT_URL} ...")

    # get_collections() is a cheap request that only works if the URL and API key are right.
    collections = qdrant_client.get_collections().collections
    names = [collection.name for collection in collections]

    print("  Connected!")
    print(f"  Collections in this cluster: {names if names else 'none yet'}")
    print("\nClient test passed.")
