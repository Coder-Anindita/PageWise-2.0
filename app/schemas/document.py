"""
document.py — The shape of the /documents upload response.

The request is a file upload (not JSON), so it needs no schema here.
The response is the summary that ingest_file() already returns:

    {"source": "leave_policy.pdf", "pages": 5, "chunks": 6}

Usage:
    from app.schemas.document import UploadResponse
"""

from pydantic import BaseModel


class UploadResponse(BaseModel):
    source: str    # the file name, e.g. "leave_policy.pdf"
    pages: int     # how many pages were read
    chunks: int    # how many chunks were saved in Qdrant


class DocumentSummary(BaseModel):
    """One stored file (GET /documents), or the file that was deleted (DELETE)."""
    source: str
    chunks: int


# ---------------------------------------------------------------------------
# Quick isolated test (no API calls, free)
# Run from the project root:   python -m app.schemas.document
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # ingest_file() returns a dict; ** unpacks it into the class
    summary = {"source": "leave_policy.pdf", "pages": 5, "chunks": 6}
    response = UploadResponse(**summary)
    print(response)

    assert response.chunks == 6
    print("Document schema test passed.")
