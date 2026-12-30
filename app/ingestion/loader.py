"""
loader.py — Step 1 of ingestion: read a file into Document objects.

A Document is just two things:
    text      -> the words we will later search
    metadata  -> where those words came from (file name, page number, ...)

The metadata is what makes citations possible later. If we lose it here,
the final answer can never say "see report.pdf, page 4".

Supported files:
    .pdf  -> one Document per page (so every chunk knows its page number)
    .md   -> one Document for the whole file (Markdown has no pages)

Usage:
    from app.ingestion.loader import load_document
    documents = load_document("data/sample/leave_policy.pdf")
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PyPdfError

# --- logging ---
# logging is Python's built-in way to report what the program is doing.
# It's like print(), but better for real apps:
#   - every message has a level: DEBUG < INFO < WARNING < ERROR < CRITICAL
#   - you can choose which levels to show (e.g. hide DEBUG in production)
#   - messages can go to the terminal, a file, or a monitoring service,
#     without changing this code
# getLogger(__name__) creates a logger named after this file ("app.ingestion.loader"),
# so each message shows where it came from.
# Example: logger.warning("No text on page %d", 3)  -> WARNING ... No text on page 3
# (The %d is filled in with 3. This is the standard logging style.)
logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = [".pdf", ".md"]


# --- @dataclass ---
# A dataclass is a class that mainly holds data.
# You only list the fields with their types, and Python writes the boring code for you:
#   __init__  -> so Document(text="hi", metadata={...}) works
#   __repr__  -> so print(doc) shows the fields nicely
#   __eq__    -> so two Documents with the same values are equal
# Without @dataclass you'd have to write:
#   def __init__(self, text, metadata=None):
#       self.text = text
#       self.metadata = metadata if metadata is not None else {}
@dataclass
class Document:
    """A piece of text plus information about where it came from."""

    text: str
    metadata: dict = field(default_factory=dict)


def load_pdf(file_path: Path) -> list[Document]: 
    # "load all the pages of a pdf file"
    """Read a PDF and return one Document per page."""
    reader = PdfReader(file_path)
    documents = []

    # enumerate(..., start=1) gives page numbers the way humans count: 1, 2, 3...
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        # A page with no text is usually a scanned image. We skip it and warn,
        # because empty text is useless for search.
        if not text.strip():
            logger.warning("No text found on page %d of %s, skipping it", page_number, file_path.name)
            continue

        documents.append(
            Document(
                text=text,
                metadata={
                    "source": file_path.name,
                    "file_type": "pdf",
                    "page": page_number,
                },
            )
        )

    return documents


def load_markdown(file_path: Path) -> list[Document]:
    """Read a Markdown file and return it as a single Document."""
    text = file_path.read_text(encoding="utf-8")

    if not text.strip():
        logger.warning("%s is empty, skipping it", file_path.name)
        return []

    document = Document(
        text=text,
        metadata={
            "source": file_path.name,
            "file_type": "md",
            "page": None,  # Markdown has no pages
        },
    )
    return [document]


def load_document(file_path: str | Path) -> list[Document]:
    """
    Load any supported file. This is the only function other files need to call.

    Raises:
        FileNotFoundError: the file does not exist.
        ValueError: the file type is not supported, or the PDF can't be opened.
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    extension = file_path.suffix.lower()  # "Report.PDF" -> ".pdf"

    if extension == ".pdf":
        try:
            return load_pdf(file_path)
        except PyPdfError:
            raise ValueError(f"{file_path.name} can't be opened. It may be damaged or protected with a password.")
    if extension == ".md":
        return load_markdown(file_path)

    raise ValueError(f"Unsupported file type '{extension}'. Supported: {SUPPORTED_EXTENSIONS}")


# ---------------------------------------------------------------------------
# Quick isolated test
# Run from the project root:   python -m app.ingestion.loader
# ---------------------------------------------------------------------------
if __name__ == "__main__":

    def show(documents: list[Document]) -> None:
        """Print each Document's metadata and the start of its text."""
        for doc in documents:
            preview = doc.text[:80].replace("\n", " ")
            print(f"  {doc.metadata}")
            print(f"    text: {preview}...")

    # Test 1: a PDF gives one Document per page, numbered from 1
    print("Test 1: load a PDF")
    pdf_docs = load_document("data/sample/leave_policy.pdf")
    show(pdf_docs)
    assert len(pdf_docs) == 5, "Expected 5 pages"
    assert pdf_docs[0].metadata["page"] == 1
    assert pdf_docs[4].metadata["page"] == 5
    assert pdf_docs[0].metadata["source"] == "leave_policy.pdf"

    # Test 2: a Markdown file gives one Document with no page number
    print("\nTest 2: load a Markdown file")
    md_docs = load_document("data/sample/onboarding_guide.md")
    show(md_docs)
    assert len(md_docs) == 1
    assert md_docs[0].metadata["page"] is None
    assert md_docs[0].metadata["file_type"] == "md"

    # Test 3: a file that doesn't exist should raise FileNotFoundError
    print("\nTest 3: missing file")
    try:
        load_document("data/sample/does_not_exist.pdf")
        raise AssertionError("A missing file was accepted")
    except FileNotFoundError as error:
        print(f"  Correctly rejected: {error}")

    # Test 4: an unsupported type should raise ValueError
    print("\nTest 4: unsupported file type")
    try:
        load_document("requirements.txt")
        raise AssertionError("A .txt file was accepted")
    except ValueError as error:
        print(f"  Correctly rejected: {error}")

    print("\nAll loader tests passed.")
