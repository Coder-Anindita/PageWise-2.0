<p align="center">
  <img src="ui/assets/icon.svg" alt="PageWise logo" width="72">
</p>

<h1 align="center">PageWise</h1>

<p align="center">
  Upload your documents and ask questions about them.<br>
  Every answer shows the file and page it came from.
</p>

<p align="center">
  <b>FastAPI · LangGraph · OpenAI · Qdrant · Postgres · Streamlit · DeepEval</b>
</p>

<!-- VIDEO: put the demo video link here, then delete this line and the last line of this block.
## Demo

[Watch the demo video](PASTE-YOUR-VIDEO-LINK-HERE)
-->

![An answer about zombie processes with its source, page 16](docs/images/answer.png)

<p align="center"><i>Ask a question in plain words and get an answer with its source: here, page 16 of the notes.</i></p>

## What it does

- **Answers with sources:** each answer cites the file and page, for example `[leave_policy.pdf, page 3]`.
- **Uses only your documents:** it is told to say "I don't know based on the uploaded documents" when the answer isn't there.
- **Understands follow-ups:** "explain the second one" is rewritten into a full question before searching.
- **Streams answers** while they are being written.
- **Saves conversations:** open, rename and delete them from the sidebar.
- **Manages documents:** upload, list and delete PDF and Markdown files.
- **Handles problems clearly:** limits on file size and question length, a retry when the search connection drops, and clear messages when a service is down.

## See it in action

### 1. Add a document

Upload a PDF or Markdown file. PageWise reads it, splits it into small pieces (chunks) and makes it searchable.

| | |
|---|---|
| ![Empty start screen](docs/images/start.png)<br>**Start:** nothing uploaded yet | ![OS_Full_Notes.pdf selected](docs/images/upload-file.png)<br>**Choose a file** and add it to the library |
| ![Reading the file](docs/images/reading.png)<br>**Reading** and preparing the file | ![The file in the sidebar with 115 chunks](docs/images/library.png)<br>**Ready:** the file is in the sidebar, as 115 chunks |

### 2. Ask a question

PageWise searches the document first, then writes the answer using only what it found.

![Loading message while searching](docs/images/searching.png)

### 3. Check the source

The zombie process answer at the top of this page cites page 16. This is page 16 of the same PDF, and point 4 says the same thing:

<p align="center">
  <img src="docs/images/source-page.png" alt="Page 16 of the PDF, with the section on zombie processes" width="700">
</p>

### 4. Ask a follow-up

"Can you write a small exam ready definition of **it**" never mentions zombie processes. PageWise remembers the conversation and knows what "it" means.

![A follow-up question and a short definition](docs/images/follow-up.png)

### 5. Ask something that isn't in the document

The notes are about operating systems, so PageWise says it doesn't know the capital of India instead of answering from general knowledge.

![PageWise says it doesn't know](docs/images/not-in-documents.png)

## How it works

```mermaid
flowchart TD
    UI["Streamlit page"] --> API["FastAPI"]

    subgraph Upload["Uploading a document"]
        Load["Load"] --> Clean["Clean"] --> Chunk["Split into chunks"] --> Embed["Embed"]
    end

    subgraph Ask["Asking a question (LangGraph)"]
        Rewrite["Rewrite follow-up"] --> Retrieve["Find the 5 best chunks"] --> Generate["Write a cited answer"]
    end

    API --> Load
    API --> Rewrite
    Embed --> Qdrant[("Qdrant: chunks")]
    Qdrant --> Retrieve
    Ask <--> Postgres[("Postgres: conversations")]
```

| Part | Tool |
|---|---|
| Answers | OpenAI `gpt-4o` |
| Embeddings | OpenAI `text-embedding-3-small` |
| Vector search | Qdrant Cloud |
| Workflow and chat memory | LangGraph, with Postgres (Neon) |
| API | FastAPI |
| Web page | Streamlit |
| Evaluation | DeepEval |

## Evaluation

Measured on a set of operating systems notes, with `gpt-4o` as the judge where one is needed.

| What was tested | Result |
|---|---|
| **Retriever:** does it find the right text? (25 questions) | recall 0.99, precision 0.89 |
| **Generator:** does it stick to the text and the question? (22 questions) | faithfulness 1.00, relevancy 0.98 |
| **Says "I don't know"** when the text has no answer | 3 of 3 |
| **Whole app:** quality of the final answer (5 questions) | correctness 0.94, completeness 0.88, style 0.83 |
| **Stays within the documents** | 8 of 8 |
| **Toxicity** | 8 of 8 |
| **Leaks** of personal details or the system prompt | none in 8 tests |
| **Speed** (typical) | first words in 1.6 s, full answer in 2.6 s |
| **Cost** per question | about $0.005 |

These are small test sets, run on 26-29 December 2026. The prompt, the chunking and the chat memory have changed since some of these runs, so the scores need a re-run.

The scripts are in [`evaluations/`](evaluations/). Most of them call OpenAI, so they cost money to run.

<!-- SCREENSHOT 4 (optional): the results table an eval prints in the terminal.
     Save it as docs/images/evals.png, then delete this comment around the line below.
![Evaluation results](docs/images/evals.png)
-->

## Run it yourself

You need Python (built with 3.14), an [OpenAI API key](https://platform.openai.com/), a [Qdrant Cloud](https://cloud.qdrant.io/) cluster and a Postgres database, for example from [Neon](https://neon.tech/).

**1. Get the code**

```bash
git clone https://github.com/Coder-Anindita/PageWise-2.0.git
cd PageWise-2.0
```

**2. Install the packages**

```bash
python -m venv venv
venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

**3. Add your keys**

```bash
copy .env.example .env         # Mac/Linux: cp .env.example .env
```

Open `.env` and fill in `OPENAI_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY` and `DATABASE_URL`.

**4. Start the API and the page**, in two terminals with the virtual environment active:

```bash
uvicorn app.main:app --reload
```

```bash
streamlit run ui/streamlit_app.py
```

Open http://localhost:8501. To try it quickly, upload `data/sample/leave_policy.pdf` and ask "How many sick days do I get?"

The API has its own page at http://127.0.0.1:8000/docs, where you can try every endpoint.

<!-- SCREENSHOT 5 (optional): the API page at http://127.0.0.1:8000/docs with the list of endpoints.
     Save it as docs/images/api.png, then delete this comment around the line below.
![API endpoints](docs/images/api.png)
-->

## Project structure

```
app/
  api/          endpoints: documents, chat, chats, health
  ingestion/    load, clean and split files
  embeddings/   turn text into vectors
  vectorstore/  save and search chunks in Qdrant
  retrieval/    find the best chunks for a question
  generation/   prompts, question rewriting and answers
  graph/        the LangGraph workflow
  database/     conversations in Postgres
ui/             the Streamlit page
evaluations/    eval scripts, test questions and results
data/sample/    two sample documents to try
```

## Limits

- **No login yet:** everyone who can open the app sees the same documents and conversations. Run it locally, and don't put it online as it is.
- **No scanned PDFs:** it can only read PDFs where you can select the text.
- **PDF and Markdown only**, up to 20 MB per file.
