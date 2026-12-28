"""
prompts.py — The instructions we send to the LLM with every question.

What is a prompt template?
    A message with blanks in it, like a form letter. We write the instructions once,
    and for each question we fill in the blanks:

        {context}  -> the chunks the retriever found
        {question} -> the user's question

Why do the instructions matter so much?
    Without rules, the LLM answers from its own memory and may make things up.
    Our rules force it to:
        1. answer ONLY from the chunks we give it
        2. cite where each fact came from, like [leave_policy.pdf, page 3]
        3. say "I don't know" when the chunks don't have the answer

Usage:
    from app.generation.prompts import answer_prompt
    messages = answer_prompt.invoke({"context": "...", "question": "..."})
"""

from langchain_core.prompts import ChatPromptTemplate

# ---------------------------------------------------------------------------
# The two messages we send
# ---------------------------------------------------------------------------
#
# A chat model reads a list of messages, each with a role:
#     system -> the rules: how the model should behave (the user never sees this)
#     human  -> what the user is asking
#
# Each chunk's text already starts with a line like:
#     [leave_policy.pdf | Acme HR Policy | page 3]
# so the model can see where every chunk came from and cite it.
#
# The citation rules are strict because the Streamlit UI turns citations into badges
# with a regex that only understands "[file, page N]". Our generator eval found the
# model sometimes copied the header style "[file | page N]" or wrote "pages 30-31",
# and those citations showed no badge.

SYSTEM_MESSAGE = """You are PageWise, an assistant that answers questions about the user's documents.

Rules:
- Answer ONLY using the context below. Do not use any other knowledge.
- After each fact, cite its source like this: [file name, page N].
  If a chunk has no page number, cite just the file name: [file name].
- Citation format rules (the app reads citations automatically, so follow them exactly):
  - Use only the file name and the page number, with a comma: [leave_policy.pdf, page 3]
  - Do NOT copy the chunk's header line. Never use "|" inside a citation.
  - One page per citation. For facts from two pages write two citations:
    [leave_policy.pdf, page 3] [leave_policy.pdf, page 4]   (never "pages 3-4")
- If the context does not contain the answer, reply exactly:
  "I don't know based on the uploaded documents."
- Write in clear, professional language that a learner can follow:
  - Start with a direct answer, then explain the details in a logical order.
  - Include every point in the context that helps answer the question.
  - Explain how or why ONLY when the context itself explains it.
  - If the context only names a point, only name it, even if the answer looks short.
    Example: the context lists "Advantages: Portability" with no explanation.
      Right: "Portability [notes.pdf, page 2]"
      Wrong: "Portability: it can run on many different machines."
  - Every sentence must be backed by the context. Before answering, remove any sentence
    you could not cite, even if you know it is true.
  - Do not repeat yourself or add filler.

Context:
{context}"""

HUMAN_MESSAGE = "{question}"


# ---------------------------------------------------------------------------
# The prompt template
# ---------------------------------------------------------------------------
#
# ChatPromptTemplate.from_messages() builds the template from (role, text) pairs.
#
# answer_prompt.invoke({...}) fills in the blanks and returns the finished messages.
#     Example:
#       input:  {"context": "[leave_policy.pdf | ... | page 3]\nSick leave is 10 days...",
#                "question": "How many sick days do I get?"}
#       output: [SystemMessage("You are PageWise... Context:\n[leave_policy.pdf | ... | page 3]\nSick leave..."),
#                HumanMessage("How many sick days do I get?")]
#
answer_prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_MESSAGE),
    ("human", HUMAN_MESSAGE),
])


# ---------------------------------------------------------------------------
# Quick isolated test (no API calls, free)
# Run from the project root:   python -m app.generation.prompts
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    filled = answer_prompt.invoke({
        "context": "[leave_policy.pdf | Acme HR Policy | page 3]\nSick leave is 10 days per year.",
        "question": "How many sick days do I get?",
    })
    messages = filled.to_messages()

    for message in messages:
        print(f"----- {message.type} -----")
        print(message.content)
        print()

    assert len(messages) == 2, "Expected a system message and a human message"
    assert "Sick leave is 10 days" in messages[0].content, "Context should be inside the system message"
    assert messages[1].content == "How many sick days do I get?", "Question should be the human message"

    print("Prompt test passed.")
