"""
documents.py — Upload, list and delete documents.

    GET    /documents                   ->  [{"source": "leave_policy.pdf", "chunks": 6}, ...]
    DELETE /documents/leave_policy.pdf  ->  {"source": "leave_policy.pdf", "chunks": 6}

    POST /documents   (a file: leave_policy.pdf)
                  ->  {"source": "leave_policy.pdf", "pages": 5, "chunks": 6}

What the upload does:
    1. Check the size, and save the file in a temporary folder
    2. Run the ingestion pipeline on it (load -> clean -> chunk -> embed + save in Qdrant)
    3. Only if that worked: move the file to data/raw/ and return the summary

Usage (in main.py):
    from app.api.routes import documents
    app.include_router(documents.router)
"""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import APIRouter, HTTPException, UploadFile

from app.core.config import settings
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
        unsupported type (e.g. .txt) or no readable text -> 400 with a clear message
        file too big                                     -> 413 with a clear message
    """
    # Path(...).name keeps ONLY the file name.
    # So a bad name like "../../secret.pdf" becomes "secret.pdf" and can't
    # be saved outside our folder.
    file_name = Path(file.filename).name

    # file.size is in bytes: 1 MB = 1024 * 1024 bytes
    if file.size > settings.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(
            status_code=413, detail=f"{file_name} is too big. The limit is {settings.MAX_UPLOAD_MB} MB."
        )

    # The temporary folder is deleted automatically at the end of the "with" block.
    # So a file we can't use is never kept, and never replaces a good file with the same name.
    with TemporaryDirectory() as folder:
        # Step 1: save the uploaded file to disk
        temp_path = Path(folder) / file_name
        with open(temp_path, "wb") as saved_file:
            shutil.copyfileobj(file.file, saved_file)

        # Step 2: make it searchable.
        # ValueError means the file can't be used; we turn it into a 400 error
        # so the user sees a clear message instead of "500 Internal Server Error".
        try:
            summary = ingest_file(temp_path)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error))

        # Step 3: it worked, so keep the file and send the summary back
        UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(temp_path, UPLOAD_FOLDER / file_name)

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
