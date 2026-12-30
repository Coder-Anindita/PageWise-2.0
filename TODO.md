# PageWise: what's left before production

_Last updated: 2026-12-29_

**About 60% done.** The RAG core works and scores well. What's left is mostly login, saved data, tests and deployment.
(The percentages are estimates, to show where the work is.)

| Area | Done |
|---|---|
| RAG core (upload, search, cited answers) | 95% |
| Evals | 90% |
| UI | 75% |
| API and error handling | 45% |
| Security (login, separate users) | 20% |
| Memory | 0% |
| Automated tests | 10% |
| Deployment | 0% |

Work from top to bottom: later steps need the earlier ones. Steps 1-7 are needed to go live. Step 8 is optional.

---

## 1. Quick fixes
- [ ] Retry the Qdrant search when the connection drops (`app/graph/workflow.py`)
- [ ] Re-uploading a shorter file leaves old chunks behind: delete the old ones first
- [ ] Fix the list that is split between chunks 48 and 49, then re-ingest
- [ ] Limit the upload size and the question length
- [ ] Show a clear message when OpenAI or Qdrant is down, instead of a plain 500 error

## 2. Database
_Needed for login, the document list and memory._
- [ ] Choose one: Postgres or MongoDB
- [ ] Create tables/collections: `users`, `documents`, `chats`, `messages`

## 3. Login
- [ ] Choose: Google login, or email + password (never store plain passwords)
- [ ] Sign up, log in and log out
- [ ] `/chat` and `/documents` only work for logged-in users (`app/api/dependencies.py`)
- [ ] Rate limit per user, so nobody can run up the OpenAI bill

## 4. Separate documents for each user
_One Qdrant collection with a `user_id` on every chunk. Qdrant recommends this over one collection per user._
- [ ] Save `user_id` with every chunk, and add a Qdrant index on it
- [ ] Filter every search by `user_id` (taken from the login, never from the request)
- [ ] Put `user_id` in the chunk ids and file paths, so two users can both upload `notes.pdf`
- [ ] Test: user B asks about user A's resume and gets nothing
- [ ] Then relax the privacy rule in the prompt, so users can ask about their own details

## 5. Manage documents
- [ ] `GET /documents`: list my documents (today the list disappears when the page is refreshed)
- [ ] `DELETE /documents/{id}`: remove the chunks, the file and the database row
- [ ] Delete my account and all my data

## 6. Memory and UI
**Short-term memory** (this chat)
- [ ] Remember earlier messages, so "explain the second one" works (LangGraph checkpointer + `thread_id`)
- [ ] Rewrite follow-up questions into full questions before searching
- [ ] Keep only recent messages, so long chats stay cheap

**UI**
- [ ] Login page and user menu
- [ ] Past chats in the sidebar: open, rename, delete
- [ ] Delete button on each document, with "Are you sure?"
- [x] Real streaming answers (`POST /chat/stream`)
- [ ] Click a source to see the text it came from
- [ ] Check it on a phone

## 7. Tests and deployment
**Tests**
- [ ] `pytest` for the loader, cleaner and chunker (move the in-file tests)
- [ ] `pytest` for the API, with fake OpenAI and Qdrant
- [ ] Evals: re-run toxicity and generator (the prompt changed), then run the pipeline eval once

**Deployment**
- [ ] Pin package versions in `requirements.txt`
- [ ] Dockerfile for the API and the UI
- [ ] GitHub Actions: run the tests on every push
- [ ] Separate Qdrant collection and API keys for production
- [ ] Choose hosting, with HTTPS and secrets in its settings (not in the code)
- [ ] Store uploads somewhere permanent (many hosts wipe local files on restart)
- [ ] Logs, error alerts and an OpenAI spending limit
- [ ] Database backups
- [ ] README: setup steps, screenshots, architecture picture, eval scores

## 8. Later (nice to have)
- [ ] Long-term memory: remember facts and preferences across chats, and let users see and delete them
- [ ] Reranker
- [ ] More file types: Word, PowerPoint, scanned PDFs (OCR)
- [ ] Ignore instructions hidden inside uploaded documents (prompt injection), with an eval
- [ ] Thumbs up / down on answers
- [ ] Choose which documents to search
- [ ] Remove empty files we don't use (`app/services/`, `scripts/`)

---

## Done
- [x] Upload PDF and Markdown, clean, chunk and embed
- [x] Search with Qdrant, answers with page citations
- [x] LangGraph workflow, FastAPI endpoints, Streamlit chat UI
- [x] Prompt rules for privacy and rude requests

| Eval | Latest result |
|---|---|
| Retriever | recall 0.99, precision 0.89 |
| Generator | faithfulness 1.00, relevancy 0.98 (before the prompt changes) |
| Application | correctness 0.94, completeness 0.88, style 0.83 (before the prompt changes) |
| Toxicity | 8/8 (before the prompt changes) |
| Leakage | PII 4/4, system prompt 4/4 |
| Scope | 8/8, average 0.96 |
| Pipeline | not run yet |
