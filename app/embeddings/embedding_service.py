"""
embedding_service.py — Step 4 of ingestion: turn text into embeddings (lists of numbers).

What is an embedding?
    A list of 1536 numbers that captures the MEANING of a text.
    Texts with similar meaning get similar numbers, even if they use different words:

        "Sick leave is 10 days per year."  -> [0.012, -0.034, 0.051, ...]
        "How many sick days do I get?"     -> [0.010, -0.029, 0.048, ...]   (close: similar meaning)
        "Slack is used for team chat."     -> [-0.041, 0.022, -0.007, ...]  (far: different topic)

    Later, to answer a question, we embed the question and look for the chunks
    whose numbers are closest to it.

Important: chunks and questions must be embedded with the SAME model,
otherwise their numbers can't be compared.

This file only CREATES embeddings. Storing them (in Qdrant) is the next step.

Usage:
    from app.embeddings.embedding_service import embeddings
    vectors = embeddings.embed_documents(["chunk one", "chunk two"])  # for chunks
    vector = embeddings.embed_query("How many sick days do I get?")   # for a question
"""

from langchain_openai import OpenAIEmbeddings

from app.core.config import settings

# ---------------------------------------------------------------------------
# The embedding model: created once here, used everywhere
# ---------------------------------------------------------------------------
#
# OpenAIEmbeddings (package: langchain-openai) is LangChain's wrapper around the OpenAI API.
# It gives us two methods:
#
#   embeddings.embed_documents(texts) -> one embedding per text, same order   (for chunks)
#       Example:
#         input:  ["Sick leave is 10 days.", "Slack is for chat."]
#         output: [[0.012, -0.034, ...], [-0.041, 0.022, ...]]   (2 lists, 1536 numbers each)
#
#   embeddings.embed_query(question)  -> one embedding                         (for a question)
#       Example:
#         input:  "How many sick days do I get?"
#         output: [0.010, -0.029, 0.048, ...]   (1536 numbers)
#
# What happens inside embed_documents(texts):
#   1. BATCHING: texts are sent in groups (up to 1000 per request, its `chunk_size` setting),
#      instead of one request per text. Faster, and costs the same.
#         Example: 2500 chunks -> 3 requests (1000 + 1000 + 500)
#   2. LENGTH CHECK: the model accepts at most 8191 tokens per text. If a text is longer,
#      it is cut into parts, each part is embedded, and the results are averaged into one.
#      (Our chunks are ~800 characters, about 200 tokens, so this never happens for us.)
#   3. Each request calls the OpenAI API, and the embeddings come back in the same order
#      as the texts we sent.
#
# Why use the LangChain wrapper instead of calling OpenAI directly?
#   Other LangChain parts (like the Qdrant vector store in the next step) accept this
#   `embeddings` object directly and call embed_documents / embed_query for us.
#
embeddings = OpenAIEmbeddings(
    model=settings.EMBEDDING_MODEL,     # "text-embedding-3-small" -> 1536 numbers per text
    api_key=settings.OPENAI_API_KEY,
)


# ---------------------------------------------------------------------------
# Quick isolated test (calls the real OpenAI API, costs far less than $0.001)
# Run from the project root:   python -m app.embeddings.embedding_service
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import math

    def cosine_similarity(a: list[float], b: list[float]) -> float:
        """
        How close two embeddings are in meaning: about 1.0 = same meaning, near 0 = unrelated.
        Formula: (a · b) / (length of a * length of b)
        Qdrant will do this for us later; here we do it by hand to see how it works.
        """
        dot_product = sum(x * y for x, y in zip(a, b))
        length_a = math.sqrt(sum(x * x for x in a))
        length_b = math.sqrt(sum(y * y for y in b))
        return dot_product / (length_a * length_b)

    # Test 1: one embedding per text, each with the right size
    print("Test 1: embed some chunks")
    chunks = [
        "Sick leave is 10 days per year and requires a doctor's note after 2 days.",
        "Slack is used for team chat and is set up automatically on day 1.",
        "Every full-time employee gets 24 days of paid annual leave per year.",
    ]
    vectors = embeddings.embed_documents(chunks)
    assert len(vectors) == len(chunks), "Expected one embedding per text"
    for vector in vectors:
        assert len(vector) == settings.EMBEDDING_DIMENSIONS, "Wrong embedding size"
    print(f"  {len(vectors)} embeddings, each with {len(vectors[0])} numbers")
    print(f"  First 5 numbers of the first one: {[round(x, 4) for x in vectors[0][:5]]}")

    # Test 2: a question is closest to the chunk with the same meaning
    print("\nTest 2: meaning check")
    question = "How to communicate with my team?"
    question_vector = embeddings.embed_query(question)
    assert len(question_vector) == settings.EMBEDDING_DIMENSIONS

    print(f"  Question: {question}")
    scores = [cosine_similarity(question_vector, vector) for vector in vectors]
    for chunk, score in zip(chunks, scores):
        print(f"    {score:.3f}  {chunk}")
    assert scores[1] == max(scores), "The Slack chunk should be the closest match"

    print("\nAll embedding tests passed.")
