"""
documents.py — Upload, list and delete documents.

    GET    /documents                   ->  [{"source": "leave_policy.pdf", "chunks": 6}, ...]
    DELETE /documents/leave_policy.pdf  ->  {"source": "leave_policy.pdf", "chunks": 6}

    POST /documents   (a file: leave_policy.pdf)
                  ->  {"source": "leave_policy.pdf", "pages": 5, "chunks": 6}

What the upload does:
    1. Save the uploaded file in data/raw/
    2. Run the ingestion pipeline on it (load -> clean -> chunk -> embed + save in Qdrant)
    3. Return the summary

Usage (in main.py):
    from app.api.routes import documents
    app.include_router(documents.router)
"""

import shutil
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile

from app.ingestion.pipeline import ingest_file
from app.schemas.document import DocumentSummary, UploadResponse
from app.vectorstore.repository import delete_document, list_documents

router = APIRouter(tags=["documents"])

# Where uploaded files are saved (this folder is in .gitignore)
UPLOAD_FOLDER = Path("data/raw")


@router.post("/documents", response_model=UploadResponse)
def upload_document(file: UploadFile) -> UploadResponse:
    """
    Example:
        input:  leave_policy.pdf (uploaded file)
        output: {"source": "leave_policy.pdf", "pages": 5, "chunks": 6}

    Errors:
        unsupported type (e.g. .txt) -> 400 with a clear message
    """
    # Path(...).name keeps ONLY the file name.
    # So a bad name like "../../secret.pdf" becomes "secret.pdf" and can't
    # be saved outside our folder.
    file_name = Path(file.filename).name
    save_path = UPLOAD_FOLDER / file_name

    # Step 1: save the uploaded file to disk
    UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
    with open(save_path, "wb") as saved_file:
        shutil.copyfileobj(file.file, saved_file)

    # Step 2: make it searchable.
    # The loader raises ValueError for unsupported types; we turn it into a 400 error
    # so the user sees a clear message instead of "500 Internal Server Error".
    try:
        summary = ingest_file(save_path)
    except ValueError as error:
        save_path.unlink()  # don't keep a file we couldn't use
        raise HTTPException(status_code=400, detail=str(error))

    # Step 3: send the summary back
    return UploadResponse(**summary)


@router.get("/documents", response_model=list[DocumentSummary])
def get_documents():
    """All stored documents, in alphabetical order."""
    return list_documents()


@router.delete("/documents/{file_name}", response_model=DocumentSummary)
def remove_document(file_name: str):
    """
    Delete a document: its chunks in Qdrant and the uploaded file in data/raw/.
    There is no login yet, so anyone who can open the app can delete documents.
    """
    file_name = Path(file_name).name   # same protection as in the upload

    deleted_chunks = delete_document(file_name)
    if deleted_chunks == 0:
        raise HTTPException(status_code=404, detail=f"{file_name} was not found.")

    # missing_ok=True -> no error if the file is not there (like our sample files)
    (UPLOAD_FOLDER / file_name).unlink(missing_ok=True)
    return DocumentSummary(source=file_name, chunks=deleted_chunks)
