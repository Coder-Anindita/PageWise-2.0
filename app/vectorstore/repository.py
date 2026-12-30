"""
repository.py — Save chunks in Qdrant and search them.

The "repository" is the only place in the app that talks to the vector database.
Other files just call add_chunks() and search(), and never need to know Qdrant details.

What it does:
    1. Make sure our collection exists (create it the first time).
    2. add_chunks(chunks) -> embed each chunk and save it in Qdrant.
    3. search(question)   -> embed the question and return the most similar chunks.
    4. list_documents()   -> which files are stored, and how many chunks each has.
    5. delete_document(name) -> remove all chunks of one file.
    6. delete_old_chunks(name, chunks) -> after a re-upload, remove what is left of the old version.

Usage:
    from app.vectorstore.repository import add_chunks, search
    add_chunks(chunks)                                  # chunks from chunk_documents()
    results = search("How many sick days do I get?")    # list of (chunk, score)
"""

import logging
import uuid

# LangChain has its own Document class (text is called "page_content").
# Our loader also has a class called Document, so we give LangChain's one another name.
from langchain_core.documents import Document as LangChainDocument
from langchain_qdrant import QdrantVectorStore
from qdrant_client.models import Distance, FieldCondition, Filter, HasIdCondition, MatchValue, PayloadSchemaType, VectorParams

from app.core.config import settings
from app.embeddings.embedding_service import embeddings
from app.ingestion.loader import Document
from app.vectorstore.client import qdrant_client

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Step 1: make sure the collection exists
# ---------------------------------------------------------------------------

def create_collection_if_missing() -> None:
    """
    Create our collection the first time; do nothing if it already exists.

    A collection must know two things up front:
        size     -> how many numbers each vector has (1536 for text-embedding-3-small).
                    Qdrant refuses vectors of any other size.
        distance -> how to measure "similar". COSINE = the cosine similarity we
                    calculated by hand in embedding_service.py (1.0 = same meaning).
    """
    if qdrant_client.collection_exists(settings.QDRANT_COLLECTION):
        return

    qdrant_client.create_collection(
        collection_name=settings.QDRANT_COLLECTION,
        vectors_config=VectorParams(size=settings.EMBEDDING_DIMENSIONS, distance=Distance.COSINE),
    )
    logger.info("Created Qdrant collection %r", settings.QDRANT_COLLECTION)


# This runs once, when this file is first imported.
# The collection must exist BEFORE we create the vector store below.
create_collection_if_missing()

# An index on the file name, like an index in MongoDB. Qdrant needs it to count and
# filter chunks by file. If it already exists, this changes nothing.
qdrant_client.create_payload_index(
    settings.QDRANT_COLLECTION, "metadata.source", PayloadSchemaType.KEYWORD
)


# ---------------------------------------------------------------------------
# Step 2: the LangChain vector store
# ---------------------------------------------------------------------------
#
# QdrantVectorStore (package: langchain-qdrant) joins three things together:
#     qdrant_client -> WHERE to save (our Qdrant Cloud cluster)
#     collection    -> WHICH collection inside it
#     embeddings    -> HOW to turn text into vectors (our OpenAIEmbeddings)
#
# Because it has the embeddings object, it embeds for us:
#     add_documents(docs)              -> embeds each doc's text, then saves it
#     similarity_search_with_score(q)  -> embeds the question, then searches
#
# Each saved point looks like this in Qdrant:
#     id:      "3f2b9c1e-..."                   (see make_point_id below)
#     vector:  [0.012, -0.034, ...]             (1536 numbers)
#     payload: {"page_content": "[leave_policy.pdf | ... | page 3]\nSick leave is ...",
#               "metadata": {"source": "leave_policy.pdf", "page": 3, "chunk_id": ..., ...}}
#
vector_store = QdrantVectorStore(
    client=qdrant_client,
    collection_name=settings.QDRANT_COLLECTION,
    embedding=embeddings,
)


# ---------------------------------------------------------------------------
# Saving and searching
# ---------------------------------------------------------------------------

def make_point_id(chunk_id: str) -> str:
    """
    Turn our chunk_id into the id format Qdrant accepts (a UUID).

    Qdrant ids must be a number or a UUID, so "leave_policy.pdf-chunk-0" can't be used directly.
    uuid5 always gives the SAME UUID for the same text. That matters:
    if you upload the same file twice, each chunk gets the same id again, so Qdrant
    REPLACES the old point instead of saving a duplicate.

    Example:
        input:  "leave_policy.pdf-chunk-0"
        output: "5d9a6c64-..." (always this same value for this input)
    """
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def add_chunks(chunks: list[Document]) -> int:
    """
    Embed and save chunks (the output of chunk_documents) in Qdrant.
    Returns how many chunks were saved.

    Steps:
        1. Convert each of our Documents to a LangChain Document
           (same data, LangChain just calls the text "page_content").
        2. Make one id per chunk from its chunk_id.
        3. vector_store.add_documents embeds all texts (in batches) and saves them.
    """
    if not chunks:
        return 0

    langchain_docs = [LangChainDocument(page_content=chunk.text, metadata=chunk.metadata) for chunk in chunks]
    ids = [make_point_id(chunk.metadata["chunk_id"]) for chunk in chunks]

    vector_store.add_documents(langchain_docs, ids=ids)
    logger.info("Saved %d chunks in %r", len(chunks), settings.QDRANT_COLLECTION)
    return len(chunks)


def search(question: str, k: int = settings.TOP_K) -> list[tuple[LangChainDocument, float]]:
    """
    Find the k chunks most similar in meaning to the question.

    Returns a list of (chunk, score) pairs, best first. score is the cosine similarity
    (higher = more similar). Each chunk has .page_content (text) and .metadata (source, page...).

    Example:
        input:  "How many sick days do I get?"
        output: [(Document(page_content="[leave_policy.pdf | ... | page 3]\\nSick leave is...",
                           metadata={"source": "leave_policy.pdf", "page": 3, ...}), 0.71),
                 ...]
    """
    return vector_store.similarity_search_with_score(question, k=k)


# ---------------------------------------------------------------------------
# Listing and deleting files
# ---------------------------------------------------------------------------

def list_documents() -> list[dict]:
    """
    List the stored files. facet() counts the chunks for each file name,
    like GROUP BY in SQL.

    Example output:
        [{"source": "leave_policy.pdf", "chunks": 6}, {"source": "onboarding_guide.md", "chunks": 7}]
    """
    result = qdrant_client.facet(settings.QDRANT_COLLECTION, key="metadata.source", limit=1000, exact=True)
    # After a delete, Qdrant can still return the file name with a count of 0, so we skip those
    documents = [{"source": hit.value, "chunks": hit.count} for hit in result.hits if hit.count > 0]
    return sorted(documents, key=lambda document: document["source"].lower())


def delete_document(source: str) -> int:
    """
    Delete all chunks of one file. Returns how many were deleted (0 = no such file).

    Example:
        input:  "leave_policy.pdf"
        output: 6
    """
    # The filter means: metadata.source must be exactly this file name
    this_file = Filter(must=[FieldCondition(key="metadata.source", match=MatchValue(value=source))])

    chunks = qdrant_client.count(settings.QDRANT_COLLECTION, count_filter=this_file).count
    if chunks > 0:
        qdrant_client.delete(settings.QDRANT_COLLECTION, points_selector=this_file)
        logger.info("Deleted %d chunks of %s", chunks, source)
    return chunks


def delete_old_chunks(source: str, new_chunks: list[Document]) -> None:
    """
    After a file is uploaded again, delete the chunks that only the old version had.

    Example: the old notes.pdf had 10 chunks (0-9), the new one has 6 (0-5).
        add_chunks() replaced chunks 0-5, because they have the same ids.
        Chunks 6-9 are still the old text, so we delete them here.
    """
    new_ids = [make_point_id(chunk.metadata["chunk_id"]) for chunk in new_chunks]

    # must = from this file, must_not = one of the chunks we just saved
    old_chunks = Filter(
        must=[FieldCondition(key="metadata.source", match=MatchValue(value=source))],
        must_not=[HasIdCondition(has_id=new_ids)],
    )
    qdrant_client.delete(settings.QDRANT_COLLECTION, points_selector=old_chunks)


# ---------------------------------------------------------------------------
# Quick isolated test (uses Qdrant Cloud and the OpenAI API; costs far less than $0.01)
# Run from the project root:   python -m app.vectorstore.repository
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from app.ingestion.chunker import chunk_documents
    from app.ingestion.cleaner import clean_documents
    from app.ingestion.loader import load_document

    def count_points() -> int:
        """How many points (chunks) are stored in our collection."""
        return qdrant_client.count(settings.QDRANT_COLLECTION).count

    # Test 1: make_point_id gives the same UUID for the same chunk_id
    print("Test 1: point ids")
    assert make_point_id("leave_policy.pdf-chunk-0") == make_point_id("leave_policy.pdf-chunk-0")
    assert make_point_id("leave_policy.pdf-chunk-0") != make_point_id("leave_policy.pdf-chunk-1")
    print(f"  leave_policy.pdf-chunk-0 -> {make_point_id('leave_policy.pdf-chunk-0')}")

    # Test 2: save the two sample files
    print("\nTest 2: save the sample files")
    sample_chunks = []
    for path in ["data/sample/leave_policy.pdf", "data/sample/onboarding_guide.md"]:
        sample_chunks += chunk_documents(clean_documents(load_document(path)))
    saved = add_chunks(sample_chunks)
    points_after_first_save = count_points()
    print(f"  Saved {saved} chunks. Points in collection: {points_after_first_save}")

    # Test 3: saving the same chunks again replaces them instead of adding duplicates
    print("\nTest 3: save again (no duplicates)")
    add_chunks(sample_chunks)
    assert count_points() == points_after_first_save, "Saving twice should not create duplicates"
    print(f"  Points in collection: {count_points()} (unchanged)")

    # Test 4: search finds the right chunk for each question
    print("\nTest 4: search")
    questions = [
        ("How many sick days do I get?", "leave_policy.pdf"),
        ("How do I chat with my team?", "onboarding_guide.md"),
    ]
    for question, expected_source in questions:
        results = search(question, k=3)
        print(f"  Question: {question}")
        for chunk, score in results:
            preview = chunk.page_content.split("\n", 1)[1][:70].replace("\n", " ")
            print(f"    {score:.3f}  {chunk.metadata['chunk_id']} (page {chunk.metadata['page']}): {preview}...")
        assert len(results) == 3
        assert results[0][0].metadata["source"] == expected_source, f"Best match should come from {expected_source}"

    # Test 5: list and delete, with a small made-up file (your real files are not touched)
    print("\nTest 5: list and delete")
    test_file = "repository_delete_test.md"
    before = list_documents()
    add_chunks([Document(text="A test.", metadata={"source": test_file, "page": None, "chunk_id": f"{test_file}-chunk-0"})])
    assert {"source": test_file, "chunks": 1} in list_documents()
    assert delete_document(test_file) == 1
    assert delete_document(test_file) == 0, "Deleting it again should find nothing"
    assert list_documents() == before, "The other files should not change"
    print(f"  Files: {before}")

    print("\nAll repository tests passed.")
