"""
cleaner.py — Step 2 of ingestion: remove junk from the text the loader produced.

Why clean at all?
    Text pulled out of PDFs is messy: headers and footers repeat on every page,
    words are split across lines with hyphens, quotes are "curly", spacing is uneven.
    That junk ends up inside chunks and embeddings, and makes search less accurate.

What this file does NOT touch:
    The metadata (source, page, ...). Cleaning changes the words, never where they
    came from, so citations still work.

Usage:
    from app.ingestion.loader import load_document
    from app.ingestion.cleaner import clean_documents

    documents = load_document("data/sample/leave_policy.pdf")
    cleaned = clean_documents(documents)
"""

import logging
import re
import unicodedata
from collections import Counter

from app.ingestion.loader import Document

logger = logging.getLogger(__name__)


# Characters that look almost the same but are different to a computer.
# We swap each one for its plain keyboard version, so that a user typing
# doctor's (straight ') still matches doctor’s (curly ’) in the document.
CHARACTER_REPLACEMENTS = {
    "‘": "'",   # ‘  left single quote
    "’": "'",   # ’  right single quote / curly apostrophe
    "“": '"',   # “  left double quote
    "”": '"',   # ”  right double quote
    "–": "-",   # –  en dash
    "—": "-",   # —  em dash
    "•": "-",   # •  bullet point
    "­": "",    #    soft hyphen (invisible, used by PDFs for line breaking)
    "​": "",    #    zero-width space (invisible)
}

# A line is treated as a header/footer if it appears on at least this share of pages.
# 0.6 = on 60% or more of the pages.
REPEATED_LINE_SHARE = 0.6

# Header/footer detection only makes sense with enough pages to compare.
MIN_PAGES_FOR_REPEATED_LINES = 3

# A line that is only a page number, like "Page 3" or "Page 3 of 5".
# Used by remove_page_numbers() and build_header(), so it lives here once.
PAGE_NUMBER_PATTERN = r"^\s*page\s+\d+(\s+of\s+\d+)?\s*$"


# ---------------------------------------------------------------------------
# Small steps: each one fixes ONE kind of problem in a piece of text
# ---------------------------------------------------------------------------

def normalize_characters(text: str) -> str:
    """
    Replace look-alike characters with plain ones.

    1. Windows line endings (\\r\\n) become \\n, so every later step sees the same newlines.
    2. unicodedata.normalize("NFKC") turns "compatibility" characters into normal ones,
       e.g. the single ligature character "ﬁ" -> "fi", and a non-breaking space -> normal space.
    3. CHARACTER_REPLACEMENTS swaps curly quotes, dashes and invisible characters.

    Example:
        input:  "The doctor’s note — “required”"
        output: "The doctor's note - \"required\""
    """
    text = text.replace("\r\n", "\n")
    text = unicodedata.normalize("NFKC", text)
    for old, new in CHARACTER_REPLACEMENTS.items():
        text = text.replace(old, new)
    return text


def remove_page_numbers(text: str) -> str:
    """
    Delete lines that are only a page number, like "Page 3" or "Page 3 of 5".

    The pattern, piece by piece:
        ^ and $          -> the whole line must match, not just part of it
        \\s*              -> optional spaces
        page\\s+\\d+       -> the word "page", spaces, then a number
        (\\s+of\\s+\\d+)?   -> optionally " of 5"
    re.IGNORECASE makes "PAGE 3" and "page 3" match too.
    re.MULTILINE makes ^ and $ work on every line, not only the start/end of the text.

    Example:
        input:  "Sick leave is 10 days.\\nPage 3 of 5"
        output: "Sick leave is 10 days.\\n"
    """
    return re.sub(PAGE_NUMBER_PATTERN, "", text, flags=re.IGNORECASE | re.MULTILINE)


def fix_broken_words(text: str) -> str:
    """
    Join words that a PDF split across two lines with a hyphen.

    (\\w)-\\n(\\w) means: a letter, a hyphen, a line break, then a letter.
    We keep both letters (\\1 and \\2) and drop the "-\\n" between them.

    Note: a real hyphenated word that happens to break at the hyphen
    ("part-\\ntime") also becomes "parttime". That's rare and an accepted trade-off.

    Example:
        input:  "All employ-\\nees get 24 days."
        output: "All employees get 24 days."
    """
    return re.sub(r"(\w)-\n(\w)", r"\1\2", text)


def fix_whitespace(text: str) -> str:
    """
    Tidy up spaces and blank lines.

    1. Several spaces/tabs inside a line become one space.
       (?<=\\S) means "only after a non-space character", so spaces at the START
       of a line are kept. That protects Markdown indentation like nested lists.
    2. Spaces at the end of each line are removed.
    3. Three or more line breaks in a row become two (one blank line).
    4. Spaces and blank lines at the very start and end are removed.

    Example:
        input:  "Annual   leave\\t is 24 days.   \\n\\n\\n\\nSick leave"
        output: "Annual leave is 24 days.\\n\\nSick leave"
    """
    text = re.sub(r"(?<=\S)[ \t]+", " ", text)
    text = re.sub(r"[ \t]+$", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_text(text: str) -> str:
    """
    Run all the small text steps in the right order.

    Order matters:
        normalize first   -> later steps only need to handle plain characters
        page numbers next -> they're whole lines, so remove them while lines are intact
        broken words      -> join "employ-\\nees" before whitespace is tidied
        whitespace last   -> clean up the gaps the other steps left behind

    Example:
        input:  "  Sick leave is 10   days.\\nA doctor’s note is re-\\nquired.\\nPage 3 of 5  "
        output: "Sick leave is 10 days.\\nA doctor's note is required."
    """
    text = normalize_characters(text)
    text = remove_page_numbers(text)
    text = fix_broken_words(text)
    text = fix_whitespace(text)
    return text


# ---------------------------------------------------------------------------
# Steps that need to look at ALL pages of a file together
# ---------------------------------------------------------------------------

def find_repeated_lines(documents: list[Document]) -> set[str]:
    """
    Find lines that repeat on most pages: these are headers and footers.

    How it works:
        1. For each page, collect its distinct lines (a set, so a line counts once per page).
        2. Counter adds up on how many pages each line appears.
        3. Lines on at least 60% of the pages are returned.

    Returns an empty set for files with fewer than 3 pages, because with only
    1 or 2 pages we can't tell a header apart from normal text.

    Example (5 pages, each starting with the same title line):
        input:  5 Documents whose text all start with "BrightLeaf Labs - Leave Policy (v3.2)"
        output: {"BrightLeaf Labs - Leave Policy (v3.2)"}
    """
    if len(documents) < MIN_PAGES_FOR_REPEATED_LINES:
        return set()

    line_counts = Counter()
    for doc in documents:
        lines_on_this_page = {line.strip() for line in doc.text.splitlines() if line.strip()}
        line_counts.update(lines_on_this_page)

    min_pages = len(documents) * REPEATED_LINE_SHARE
    return {line for line, count in line_counts.items() if count >= min_pages}


def remove_lines(text: str, lines_to_remove: set[str]) -> str:
    """
    Remove every line whose text (ignoring surrounding spaces) is in lines_to_remove.

    Example:
        input:  text = "Leave Policy (v3.2)\\nSick leave is 10 days."
                lines_to_remove = {"Leave Policy (v3.2)"}
        output: "Sick leave is 10 days."
    """
    kept_lines = [line for line in text.splitlines() if line.strip() not in lines_to_remove]
    return "\n".join(kept_lines)


def build_header(documents: list[Document], repeated_lines: set[str]) -> str:
    """
    Turn the repeated header/footer lines into one clean "header" string to keep as metadata.

    Why: we remove headers from the page TEXT (they add noise to every chunk),
    but the information in them, like the document's title and version, is useful.
    So we keep it once, cleanly, in metadata. The chunker can use it later.

    How:
        1. Go through the first page's lines in order (a set has no order, so we
           use the page to keep the lines in the order they appear).
        2. Keep lines that are in repeated_lines and are NOT just a page number.
        3. Clean them and join with " | " if there's more than one.

    Returns "" if there are no repeated lines.

    Example:
        input:  first page text = "Leave Policy (v3.2)\\nSick leave is 10 days."
                repeated_lines  = {"Leave Policy (v3.2)"}
        output: "Leave Policy (v3.2)"
    """
    if not documents or not repeated_lines:
        return ""

    header_parts = []
    for line in documents[0].text.splitlines():
        line = line.strip()
        is_page_number = re.match(PAGE_NUMBER_PATTERN, line, flags=re.IGNORECASE)
        if line in repeated_lines and not is_page_number and line not in header_parts:
            header_parts.append(clean_text(line))

    return " | ".join(header_parts)


# ---------------------------------------------------------------------------
# Main entry point: the only function other files need to call
# ---------------------------------------------------------------------------

def clean_documents(documents: list[Document]) -> list[Document]:
    """
    Clean the Documents of ONE file (exactly what load_document returns).

    Steps:
        1. Find header/footer lines repeated across the file's pages.
        2. Save them once as a clean "header" string (see build_header).
        3. For each page: remove those lines from the text, then run clean_text.
        4. Return NEW Documents with the cleaned text and a copy of the same metadata,
           plus "header" if one was found.
           (We don't change the originals, so you can still compare before vs after.)
        5. Pages that end up empty are dropped, with a warning.

    Example:
        input:  [Document(text="Leave Policy (v3.2)\\nSick leave is 10   days.\\nPage 3 of 5",
                          metadata={"source": "leave_policy.pdf", "page": 3}), ...]
        output: [Document(text="Sick leave is 10 days.",
                          metadata={"source": "leave_policy.pdf", "page": 3,
                                    "header": "Leave Policy (v3.2)"}), ...]
    """
    repeated_lines = find_repeated_lines(documents)
    header = build_header(documents, repeated_lines)
    if repeated_lines:
        logger.info("Removing %d repeated header/footer line(s), saved as header: %r", len(repeated_lines), header)

    cleaned_documents = []
    for doc in documents:
        text = remove_lines(doc.text, repeated_lines)
        text = clean_text(text)

        if not text:
            logger.warning("Page %s of %s is empty after cleaning, skipping it",
                           doc.metadata.get("page"), doc.metadata.get("source"))
            continue

        # dict(doc.metadata) makes a copy, so the new and old Document don't share one dict.
        metadata = dict(doc.metadata)
        if header:
            metadata["header"] = header  # only files with a real header get this key

        cleaned_documents.append(Document(text=text, metadata=metadata))

    return cleaned_documents


# ---------------------------------------------------------------------------
# Quick isolated test
# Run from the project root:   python -m app.ingestion.cleaner
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from app.ingestion.loader import load_document

    # Test 1: each small step, using the exact examples from the docstrings above
    print("Test 1: small steps")
    assert normalize_characters("The doctor’s note — “required”") == 'The doctor\'s note - "required"'
    assert remove_page_numbers("Sick leave is 10 days.\nPage 3 of 5") == "Sick leave is 10 days.\n"
    assert fix_broken_words("All employ-\nees get 24 days.") == "All employees get 24 days."
    assert fix_whitespace("Annual   leave\t is 24 days.   \n\n\n\nSick leave") == "Annual leave is 24 days.\n\nSick leave"
    assert clean_text("  Sick leave is 10   days.\nA doctor’s note is re-\nquired.\nPage 3 of 5  ") == \
        "Sick leave is 10 days.\nA doctor's note is required."
    assert remove_lines("Leave Policy (v3.2)\nSick leave is 10 days.", {"Leave Policy (v3.2)"}) == "Sick leave is 10 days."
    example_page = Document(text="Leave Policy (v3.2)\nSick leave is 10 days.")
    assert build_header([example_page], {"Leave Policy (v3.2)"}) == "Leave Policy (v3.2)"
    assert build_header([example_page], set()) == "", "No repeated lines -> no header"
    print("  All 7 examples give the expected output")

    # Test 2: clean the real sample PDF
    print("\nTest 2: clean the sample PDF")
    pdf_docs = load_document("data/sample/leave_policy.pdf")
    cleaned_pdf = clean_documents(pdf_docs)

    print("  --- page 3 BEFORE ---")
    print(pdf_docs[2].text)
    print("  --- page 3 AFTER ---")
    print(cleaned_pdf[2].text)

    header = "BrightLeaf Labs - Employee Leave Policy (v3.2)"
    assert len(cleaned_pdf) == 5, "No page should be lost"
    for doc in cleaned_pdf:
        assert header not in doc.text, "Header should be removed from every page"
        assert not re.search(r"Page \d+ of \d+", doc.text), "Footer should be removed"
        assert "’" not in doc.text, "Curly apostrophes should be replaced"
        assert doc.metadata["header"] == header, "Header should be saved in every page's metadata"
    assert "doctor's note" in cleaned_pdf[2].text
    assert [doc.metadata["page"] for doc in cleaned_pdf] == [1, 2, 3, 4, 5], "Page numbers must not change"
    assert "header" not in pdf_docs[0].metadata, "The original metadata must stay unchanged"
    print(f"  Page 3 metadata: {cleaned_pdf[2].metadata}")
    assert pdf_docs[0].text.startswith(header), "The original Documents must stay unchanged"

    # Test 3: Markdown keeps its structure (headings, lists, tables)
    print("\nTest 3: clean the sample Markdown")
    md_docs = load_document("data/sample/onboarding_guide.md")
    cleaned_md = clean_documents(md_docs)
    assert cleaned_md[0].text.startswith("# BrightLeaf Labs Onboarding Guide")
    assert "| Tool | What it's for | How to get access |" in cleaned_md[0].text
    assert cleaned_md[0].metadata == md_docs[0].metadata, "A 1-page file has no header to save"
    print(f"  Length before: {len(md_docs[0].text)} chars, after: {len(cleaned_md[0].text)} chars")

    print("\nAll cleaner tests passed.")
