"""
llm.py — The chat model (gpt-4o) that writes our answers.

What is the LLM's job in RAG?
    The retriever finds the right chunks. The LLM READS those chunks and writes
    a clear answer to the question, in plain language.

        question + chunks  ->  LLM  ->  "You get 10 sick days per year [leave_policy.pdf, page 3]."

This file only creates the model. The instructions we give it are in prompts.py,
and the code that sends the question + chunks is in answer_generator.py.

Usage:
    from app.generation.llm import llm
    reply = llm.invoke("Say hello")
    print(reply.content)
"""

from langchain_openai import ChatOpenAI

from app.core.config import settings

# ---------------------------------------------------------------------------
# The chat model: created once here, used everywhere
# ---------------------------------------------------------------------------
#
# ChatOpenAI (package: langchain-openai, the same one as our embeddings) is LangChain's
# wrapper around OpenAI's chat API.
#
# llm.invoke(message) -> sends the message to OpenAI and returns the reply.
#     Example:
#       input:  "What is 2 + 2? Answer with just the number."
#       output: AIMessage(content="4", ...)    (the text is in reply.content)
#
# temperature: how "creative" (random) the answers are, from 0 to 2.
#     0   -> almost the same answer every time, sticks to the facts  (what we want for RAG)
#     1+  -> more varied answers, better for stories and brainstorming
#
llm = ChatOpenAI(
    model=settings.LLM_MODEL,          # "gpt-4o"
    temperature=0,
    api_key=settings.OPENAI_API_KEY,
)


# ---------------------------------------------------------------------------
# Quick isolated test (calls the real OpenAI API, costs far less than $0.001)
# Run from the project root:   python -m app.generation.llm
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"Asking {settings.LLM_MODEL} a tiny question...")

    reply = llm.invoke("Which model are you? Answer with just the model name.")

    print(f"  Reply: {reply.content}")
    

    print("\nLLM test passed.")
