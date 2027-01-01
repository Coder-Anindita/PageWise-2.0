"""
chunker.py — Step 3 of ingestion: split cleaned pages into small chunks.

Why chunk?
    A whole page covers many topics, so its embedding is a blurry "average".
    Small chunks are focused, match questions better, and keep the LLM prompt short.

How we split:
    We use LangChain's RecursiveCharacterTextSplitter (package: langchain-text-splitters).
    It makes chunks of at most CHUNK_SIZE characters, cuts at natural boundaries
    (paragraph -> line -> sentence -> word), and repeats a little text between
    neighbouring chunks (the overlap). See the comments on `pdf_splitter` below for
    what happens inside it.

    PDF and Markdown get two versions of the same splitter: the Markdown one also
    knows about headings (#, ##, ...), so it prefers to cut right BEFORE a heading.

Each chunk is a Document (same class as the loader's) with:
    text      -> a short header line + the chunk's words
    metadata  -> the page's metadata + chunk_index + chunk_id

Usage:
    from app.ingestion.chunker import chunk_documents
    chunks = chunk_documents(cleaned_documents)
"""

from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

from app.core.config import settings
from app.ingestion.loader import Document

# ---------------------------------------------------------------------------
# The splitters: created once here, used for every page
# ---------------------------------------------------------------------------

# --- 1. PDF splitter ---
#
# What happens inside split_text(text), step by step:
#
# 1. SPLIT with the first separator that appears in the text.
#    "\n\n" first, so the text is broken into paragraphs. (If there are no empty lines,
#    it uses the next one: a new numbered point, like "8. Benefits of...".)
#
# 2. Any piece that is still bigger than chunk_size is split AGAIN with the
#    NEXT separator (a numbered point, then "\n", then ". ", then " ", then "" = single characters).
#    That's why it's called "recursive": big pieces get split into smaller ones
#    until every piece fits.
#       Example (chunk_size=800):
#         a 300-char paragraph  -> kept whole
#         a 1200-char paragraph -> split into lines, or sentences if it has no line breaks
#
# 3. MERGE the small pieces back together, in order, as long as the total stays
#    within chunk_size. So a chunk is several whole paragraphs or sentences,
#    never half a sentence (unless one sentence alone is longer than chunk_size).
#
# 4. OVERLAP: when a chunk is full, the next chunk starts by repeating the LAST
#    pieces of the previous chunk, as many as fit in chunk_overlap characters.
#    The overlap is made of WHOLE pieces (sentences or words), so it can be a bit
#    shorter than chunk_overlap, or zero if the last sentence is too long to repeat.
#       Example (chunk_size=55, chunk_overlap=30):
#         text:    "Annual leave is 24 days. Sick leave is 10 days. A doctor's note is required."
#         chunk 1: "Annual leave is 24 days. Sick leave is 10 days."
#         chunk 2: "Sick leave is 10 days. A doctor's note is required."
#                   ^^^^^^^^^^^^^^^^^^^^^^ repeated from chunk 1 (the overlap)
#
# 5. Spaces at the start and end of each chunk are stripped.
#
pdf_splitter = RecursiveCharacterTextSplitter(
    chunk_size=settings.CHUNK_SIZE,        # max characters per chunk (800)
    chunk_overlap=settings.CHUNK_OVERLAP,  # max characters repeated between chunks (150)
    # Where to cut, best first. These are patterns (regex):
    #   r"\n(?=\d+\. )"  a line break with a numbered point after it, like "8. Benefits of..."
    #                     \d+ = one or more digits, \. = a real dot,
    #                     (?=...) = "this must come next", but it is not part of the cut
    #   r"\. "           the end of a sentence (in regex, a plain "." means "any character")
    # Cutting BEFORE a numbered point keeps its list together:
    #   without it: chunk 1 ends with "8. Benefits... - Economy", and the 4th benefit is in chunk 2
    #   with it:    "8. Benefits..." and all 4 benefits are in the same chunk
    separators=["\n\n", r"\n(?=\d+\. )", "\n", r"\. ", " ", ""],
    is_separator_regex=True,
    # keep_separator="end" keeps ". " at the END of the sentence it belongs to.
    # The default puts it at the START of the next piece, which gives ugly chunks:
    #   default: ["Annual leave is 24 days", ". Sick leave is 10 days"]
    #   "end":   ["Annual leave is 24 days.", "Sick leave is 10 days."]
    keep_separator="end",
)

# --- 2. Markdown splitter ---
#
# from_language(Language.MARKDOWN) is the SAME splitter (same 5 steps as above),
# just with a Markdown-aware list of separators, best first:
#     "\n#{1,6} "    a heading: #, ##, ... up to ######   (best place to cut)
#     "```\n"        a code block
#     "\n***\n", "\n---\n", "\n___\n"   horizontal lines (section dividers)
#     "\n\n"         a paragraph
#     "\n"           a line (e.g. one list item or one table row)
#     " "            a word
#     ""             a single character (last resort)
# These separators are patterns (regex), e.g. "#{1,6}" means "1 to 6 # signs".
#
# Here we keep the default keep_separator ("start"): the heading separator stays at the
# START of the next piece, which is exactly where a heading belongs.
#
# Why not just use the PDF splitter for Markdown?
# The PDF splitter sees a heading as one more short paragraph, so it often ended a chunk
# with a heading whose content was in the NEXT chunk:
#     PDF splitter:       chunk ends with  "...Your buddy will take you.\n\n### Day 2: Meet your team"
#     Markdown splitter:  chunk ends with  "...Your buddy will take you."
#                         next chunk starts with "### Day 2: Meet your team"
#
markdown_splitter = RecursiveCharacterTextSplitter.from_language(
    Language.MARKDOWN,
    chunk_size=settings.CHUNK_SIZE,
    chunk_overlap=settings.CHUNK_OVERLAP,
)


def chunk_text(text: str, file_type: str) -> list[str]:
    """
    Split one page's text into chunks (plain strings, no metadata yet),
    using the splitter that fits the file type.

    Example (with the real settings, 800 / 150):
        input:  a 2000-character PDF page, file_type="pdf"
        output: about 3 strings, each at most 800 characters, neighbours sharing some text
    """
    if file_type == "md":
        return markdown_splitter.split_text(text)
    return pdf_splitter.split_text(text)


# ---------------------------------------------------------------------------
# Splitting Documents (the main entry point)
# ---------------------------------------------------------------------------

def build_chunk_header(metadata: dict) -> str:
    """
    A short line that tells the embedding model WHAT document a chunk is from.
    Without it, a chunk like "It is 10 days per year." has no idea it is about sick leave
    at BrightLeaf Labs. This is called a "contextual chunk header".

    Example:
        input:  {"source": "leave_policy.pdf", "page": 3, "header": "Leave Policy (v3.2)"}
        output: "[leave_policy.pdf | Leave Policy (v3.2) | page 3]"
    """
    parts = [metadata["source"]]
    if metadata.get("header"):
        parts.append(metadata["header"])
    if metadata.get("page") is not None:
        parts.append(f"page {metadata['page']}")
    return "[" + " | ".join(parts) + "]"


def chunk_documents(documents: list[Document]) -> list[Document]:
    """
    Chunk the cleaned Documents of ONE file.

    Each page is chunked on its own, so a chunk never mixes two pages and its
    page number (for citations) is always exact.

    chunk_index counts 0, 1, 2, ... across the whole file, so chunk_id is unique:
        "leave_policy.pdf-chunk-0", "leave_policy.pdf-chunk-1", ...

    Example:
        input:  [Document(text="Sick leave is 10 days...", metadata={"source": "leave_policy.pdf", "page": 3})]
        output: [Document(text="[leave_policy.pdf | page 3]\\nSick leave is 10 days...",
                          metadata={"source": "leave_policy.pdf", "page": 3,
                                    "chunk_index": 0, "chunk_id": "leave_policy.pdf-chunk-0"})]
    """
    chunks = []
    chunk_index = 0

    for doc in documents:
        header = build_chunk_header(doc.metadata)

        for piece in chunk_text(doc.text, doc.metadata["file_type"]):
            metadata = dict(doc.metadata)  # a copy, so chunks don't share one dict
            metadata["chunk_index"] = chunk_index
            metadata["chunk_id"] = f"{doc.metadata['source']}-chunk-{chunk_index}"

            chunks.append(Document(text=f"{header}\n{piece}", metadata=metadata))
            chunk_index += 1

    return chunks


# ---------------------------------------------------------------------------
# Quick isolated test
# Run from the project root:   python -m app.ingestion.chunker
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from app.ingestion.cleaner import clean_documents
    from app.ingestion.loader import load_document

    # Test 1: the overlap example from the comments above, using a tiny splitter
    print("Test 1: small examples")
    tiny_splitter = RecursiveCharacterTextSplitter(
        chunk_size=55, chunk_overlap=30, separators=["\n\n", "\n", ". ", " ", ""], keep_separator="end"
    )
    example = "Annual leave is 24 days. Sick leave is 10 days. A doctor's note is required."
    assert tiny_splitter.split_text(example) == [
        "Annual leave is 24 days. Sick leave is 10 days.",
        "Sick leave is 10 days. A doctor's note is required.",
    ]

    # A numbered point that doesn't fit in the first chunk moves to the next one as a whole
    filler = "1. Introduction\n" + "- Some text about threads.\n" * 25
    benefits = "2. Benefits\n- Responsiveness\n- Resource sharing\n- Economy\n" + "- Better use of many processors. " * 4
    assert any(benefits.strip() in chunk for chunk in chunk_text(filler + benefits, "pdf")), "The list was split"

    assert chunk_text("Short text.", "pdf") == ["Short text."], "Short text stays one chunk"
    assert chunk_text("", "pdf") == [], "Empty text gives no chunks"

    # The Markdown splitter cuts right BEFORE a heading, so each heading starts a chunk
    tiny_md_splitter = RecursiveCharacterTextSplitter.from_language(Language.MARKDOWN, chunk_size=40, chunk_overlap=0)
    md_example = "# Leave\n\nAnnual leave is 24 days.\n\n## Sick leave\n\nSick leave is 10 days."
    assert tiny_md_splitter.split_text(md_example) == [
        "# Leave\n\nAnnual leave is 24 days.",
        "## Sick leave\n\nSick leave is 10 days.",
    ]
    assert build_chunk_header({"source": "leave_policy.pdf", "page": 3, "header": "Leave Policy (v3.2)"}) == \
        "[leave_policy.pdf | Leave Policy (v3.2) | page 3]"
    assert build_chunk_header({"source": "guide.md", "page": None}) == "[guide.md]"
    print("  All examples give the expected output")

    def check_file(path: str) -> list[Document]:
        """Load, clean and chunk one file, then check the rules every chunk must follow."""
        pages = clean_documents(load_document(path))
        chunks = chunk_documents(pages)

        ids = [chunk.metadata["chunk_id"] for chunk in chunks]
        assert len(ids) == len(set(ids)), "chunk_id must be unique"

        for chunk in chunks:
            header, body = chunk.text.split("\n", 1)
            assert len(body) <= settings.CHUNK_SIZE, "Chunk body is too long"
            assert header == build_chunk_header(chunk.metadata), "Every chunk starts with its header"
            assert not body.startswith(". "), "keep_separator='end' should keep '. ' with its sentence"

        sizes = [len(chunk.text.split("\n", 1)[1]) for chunk in chunks]
        print(f"  {len(pages)} page(s) -> {len(chunks)} chunks, body sizes: {sizes}")
        return chunks

    # Test 2: the sample PDF
    print("\nTest 2: chunk the sample PDF")
    pdf_chunks = check_file("data/sample/leave_policy.pdf")
    assert {chunk.metadata["page"] for chunk in pdf_chunks} == {1, 2, 3, 4, 5}, "Every page should have chunks"
    print("  First chunk:")
    print("  " + pdf_chunks[0].text[:200].replace("\n", "\n  "))
    print(f"  Metadata: {pdf_chunks[0].metadata}")

    # Test 3: the sample Markdown
    print("\nTest 3: chunk the sample Markdown")
    md_chunks = check_file("data/sample/onboarding_guide.md")
    assert md_chunks[0].text.startswith("[onboarding_guide.md]\n# BrightLeaf Labs Onboarding Guide")
    for chunk in md_chunks:
        last_line = chunk.text.splitlines()[-1]
        assert not last_line.startswith("#"), "No chunk should end with a heading cut off from its content"
    print("  Chunks start with:", [chunk.text.split("\n")[1] for chunk in md_chunks])

    print("\nAll chunker tests passed.")
