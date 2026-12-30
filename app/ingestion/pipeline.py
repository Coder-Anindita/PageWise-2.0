"""
pipeline.py — The whole ingestion in ONE function: make a file searchable.

It runs the steps we built, in order:

    file ──► load ──► clean ──► chunk ──► embed + save in Qdrant
             (pages)  (clean     (small     (vectors stored with
                       pages)     chunks)    text and metadata)

It adds no new logic. It only calls the other files in the right order,
so the rest of the app (like the API's upload route) only needs to call ingest_file().

Usage:
    from app.ingestion.pipeline import ingest_file
    summary = ingest_file("data/sample/leave_policy.pdf")
    # {"source": "leave_policy.pdf", "pages": 5, "chunks": 6}
"""

import logging
from pathlib import Path

from app.ingestion.chunker import chunk_documents
from app.ingestion.cleaner import clean_documents
from app.ingestion.loader import load_document
from app.vectorstore.repository import add_chunks, delete_old_chunks

logger = logging.getLogger(__name__)


def ingest_file(file_path: str | Path) -> dict:
    """
    Load, clean, chunk and save one file. Returns a short summary.

    Errors from the loader are NOT caught here, on purpose:
        a missing file        -> FileNotFoundError
        an unsupported type   -> ValueError
        no readable text      -> ValueError
    They stop the pipeline before anything is saved, and whoever called us
    (later: the API) decides what message to show the user.

    Example:
        input:  "data/sample/leave_policy.pdf"
        output: {"source": "leave_policy.pdf", "pages": 5, "chunks": 6}
    """
    file_name = Path(file_path).name

    # Step 1: read the file -> one Document per page (one for Markdown)
    pages = load_document(file_path)

    # Step 2: remove junk (headers, page numbers, odd characters)
    clean_pages = clean_documents(pages)

    # Step 3: cut the pages into small chunks with a header line and chunk_id
    chunks = chunk_documents(clean_pages)

    # Nothing to search for. This happens with scanned PDFs, where each page is a picture.
    if not chunks:
        raise ValueError(
            f"No readable text found in {file_name}. If it is a scanned PDF (pictures of pages), "
            "PageWise can't read it yet. Try a version where you can select the text."
        )

    # Step 4: embed each chunk and save it in Qdrant
    saved = add_chunks(chunks)

    # Step 5: if this file was uploaded before, remove what is left of the old version.
    # We do this AFTER saving: if step 4 fails, the old version is still complete.
    delete_old_chunks(file_name, chunks)

    logger.info("%s: %d pages -> %d chunks saved", file_name, len(pages), saved)

    return {
        "source": file_name,
        "pages": len(pages),
        "chunks": saved,
    }


# ---------------------------------------------------------------------------
# Quick isolated test (uses Qdrant Cloud and the OpenAI API; costs far less than $0.01)
# Run from the project root:   python -m app.ingestion.pipeline
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from app.vectorstore.repository import search

    # Test 1: ingest both sample files
    print("Test 1: ingest the sample files")
    pdf_summary = ingest_file("data/sample/leave_policy.pdf")
    md_summary = ingest_file("data/sample/onboarding_guide.md")
    print(f"  {pdf_summary}")
    print(f"  {md_summary}")
    assert pdf_summary == {"source": "leave_policy.pdf", "pages": 5, "chunks": 6}
    assert md_summary == {"source": "onboarding_guide.md", "pages": 1, "chunks": 7}

    # Test 2: the saved chunks can be found by a search
    print("\nTest 2: search after ingesting")
    chunk, score = search("How many sick days do I get?", k=1)[0]
    print(f"  Best match: {chunk.metadata['source']}, page {chunk.metadata['page']} (score {score:.3f})")
    assert chunk.metadata["source"] == "leave_policy.pdf"

    # Test 3: bad files give a clear error and nothing is saved
    print("\nTest 3: bad files")
    for bad_path, expected_error in [
        ("data/sample/does_not_exist.pdf", FileNotFoundError),
        ("requirements.txt", ValueError),
    ]:
        try:
            ingest_file(bad_path)
            raise AssertionError(f"{bad_path} should have been rejected")
        except expected_error as error:
            print(f"  Correctly rejected: {error}")

    # Test 4: uploading a shorter version leaves no old chunks behind
    print("\nTest 4: upload a shorter version")
    from tempfile import TemporaryDirectory

    from app.vectorstore.repository import delete_document, list_documents

    before = list_documents()
    with TemporaryDirectory() as folder:
        test_file = Path(folder) / "pipeline_reupload_test.md"

        test_file.write_text("# Old version\n\n" + "The office closes at five. " * 150, encoding="utf-8")
        long_count = ingest_file(test_file)["chunks"]

        test_file.write_text("# New version\n\nThe office closes at six.", encoding="utf-8")
        short_count = ingest_file(test_file)["chunks"]

    stored = {document["source"]: document["chunks"] for document in list_documents()}
    delete_document("pipeline_reupload_test.md")   # clean up before checking
    print(f"  Old version: {long_count} chunks, new version: {short_count}, stored: {stored['pipeline_reupload_test.md']}")
    assert long_count > short_count, "The old version should have more chunks"
    assert stored["pipeline_reupload_test.md"] == short_count, "Old chunks were left behind"
    assert list_documents() == before, "The other files should not change"

    print("\nAll pipeline tests passed.")
