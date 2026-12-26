"""
streamlit_app.py — The PageWise web page (the "frontend").

It does NOT run RAG itself. It sends HTTP requests to our FastAPI server,
just like a React app calls an Express API:

    Streamlit page (port 8501)  --HTTP-->  FastAPI (port 8000)  -->  LangGraph -> Qdrant + OpenAI

Run it (two terminals, both from the project root, venv active):
    1. uvicorn app.main:app --reload
    2. streamlit run ui/streamlit_app.py

How Streamlit works (the one thing to know):
    Every click or upload re-runs this WHOLE file from top to bottom.
    Normal variables are lost on each re-run, so anything we want to keep
    (like the list of uploaded documents) goes in st.session_state.
    st.session_state is a dict that survives re-runs (like React state).
"""

import re
import time
from pathlib import Path

import requests
import streamlit as st

# Where our FastAPI server is running
API_URL = "http://127.0.0.1:8000"

# The logo files live next to this script, in ui/assets/
ASSETS = Path(__file__).parent / "assets"


# ---------------------------------------------------------------------------
# Page setup and style
# ---------------------------------------------------------------------------
# Must be the first Streamlit command in the file. page_icon is the browser-tab icon.
st.set_page_config(page_title="PageWise", page_icon=str(ASSETS / "icon.svg"), layout="centered")

# The logo in the top-left corner (above the sidebar).
# icon_image is the small version shown when the sidebar is closed.
st.logo(str(ASSETS / "logo.svg"), icon_image=str(ASSETS / "icon.svg"), size="large")

# Colours and fonts come from .streamlit/config.toml (dark theme).
#
# Streamlit has no setting for "user message in a grey bubble on the right",
# so this one small CSS rule does it.
# How it finds the bubbles: when a container gets key="user_msg_3", Streamlit gives
# it the CSS class "st-key-user_msg_3". [class*="st-key-user_msg"] means
# "any element whose class contains st-key-user_msg", so it matches every user message.
st.html(
    """
    <style>
    [class*="st-key-user_msg"] {
        background: #2F2F2F;        /* same grey as the input box */
        border-radius: 1.5rem;      /* round bubble */
        padding: 0.6rem 1.1rem;
        max-width: 75%;             /* long questions wrap instead of filling the row */
    }

    /* The send button in the chat input (key="chat_input"): a white circle with a black arrow */
    .st-key-chat_input button {
        background: #ECECEC;
        color: #000000;             /* the arrow icon takes this colour */
        border-radius: 50%;
        transition: background 0.15s;
    }
    .st-key-chat_input button:hover {
        background: #BDBDBD;        /* a bit darker when the mouse is on it */
    }
    .st-key-chat_input button:disabled {
        opacity: 0.4;               /* faded while the box is empty or an answer is loading */
    }

    /* Sidebar: the main sidebar box (key="sidebar_body") holds two parts: the top part and
       the footer. We make the box as tall as the window, and "space-between" puts the
       top part at the top and the footer at the very bottom, with empty space between. */
    .st-key-sidebar_body {
        min-height: calc(100vh - 9rem);
        justify-content: space-between;
    }
    </style>
    """
)

# Create the "memory" the first time the page loads.
# On later re-runs the key already exists, so the list is kept.
if "documents" not in st.session_state:
    st.session_state.documents = []   # e.g. [{"source": "leave_policy.pdf", "pages": 5, "chunks": 6}]

# The chat history: a list like [{"role": "user", "content": "..."}, {"role": "assistant", ...}]
if "messages" not in st.session_state:
    st.session_state.messages = []


def api_is_online():
    """Ask GET /health. True if the FastAPI server answers, False if it doesn't."""
    try:
        return requests.get(f"{API_URL}/health", timeout=2).status_code == 200
    except requests.RequestException:   # any network problem (not running, timeout...)
        return False


# ---------------------------------------------------------------------------
# Upload box: drawn in the CENTER at the start, then in the SIDEBAR
# ---------------------------------------------------------------------------
def upload_box(key):
    """
    A file picker + "Add to library" button that sends the file to POST /documents.

    key -> a unique name for the widgets. The center box and the sidebar box get
           different keys, so the sidebar one starts empty after the move.
    """
    uploaded_file = st.file_uploader("Add a PDF or Markdown file", type=["pdf", "md"], key=key)

    # We upload only when the button is clicked. Without the button, the file
    # would be sent again on EVERY re-run (because the uploader keeps its file).
    if uploaded_file is None or not st.button("Add to library", key=f"{key}_button", width="stretch"):
        return

    with st.spinner(f"Reading {uploaded_file.name}..."):
        try:
            # Same as a form upload: the API expects a field called "file"
            response = requests.post(
                f"{API_URL}/documents",
                files={"file": (uploaded_file.name, uploaded_file.getvalue())},
                timeout=300,   # big PDFs take a while to embed
            )
        except requests.ConnectionError:
            st.error("Can't reach the API. Start it first: `uvicorn app.main:app --reload`")
            return

    if response.status_code == 200:
        summary = response.json()   # {"source": ..., "pages": ..., "chunks": ...}
        st.session_state.documents.append(summary)
        st.toast(f"Added {summary['source']}", icon=":material/check_circle:")
        # Re-run the page right away, so the upload box moves from the center to the sidebar
        st.rerun()
    elif response.status_code == 400:
        # Our own error (e.g. a bad file type): FastAPI sends it as JSON {"detail": "..."}
        st.error(response.json()["detail"])
    else:
        # Any other error (like a 500 crash) comes back as plain text, NOT JSON,
        # so we must not call response.json() here. The real reason is in the API terminal.
        st.error(f"Upload failed (error {response.status_code}). Check the uvicorn terminal for details.")


# The start screen (big upload card in the center) shows only until the user
# uploads a file or asks a question. After that, the upload box lives in the sidebar.
is_start_screen = not st.session_state.documents and not st.session_state.messages


# ---------------------------------------------------------------------------
# Sidebar: the Library
# ---------------------------------------------------------------------------
def new_chat():
    """Start a fresh conversation (the uploaded documents stay in the library)."""
    st.session_state.messages = []


# The sidebar is one tall container (key="sidebar_body") with exactly two parts inside:
# the top part and the footer. Our CSS pushes them apart, so the footer sits at the bottom.
with st.sidebar, st.container(key="sidebar_body"):
    # Part 1: the top
    with st.container():
        st.button("New chat", icon=":material/edit_square:", width="stretch", on_click=new_chat)
        st.space("small")

        if not is_start_screen:
            upload_box("upload_sidebar")

        # Each uploaded document is one simple row: icon + name, with a small grey line under it
        st.caption("Your documents")
        if not st.session_state.documents:
            st.caption("Nothing yet.")
        for doc in st.session_state.documents:
            st.markdown(f":material/description: {doc['source']}")
            st.caption(f"{doc['pages']} pages · {doc['chunks']} chunks")

    # Part 2: the footer (API status, who made it, and with what)
    with st.container():
        if api_is_online():
            st.badge("API online", icon=":material/check_circle:", color="green")
        else:
            st.badge("API offline", icon=":material/error:", color="red",
                     help="Start it with: uvicorn app.main:app --reload")
        st.caption("Built by Anindita Chakraborty")
        


# ---------------------------------------------------------------------------
# Chat helpers
# ---------------------------------------------------------------------------
# Our prompt makes the LLM cite like this:  [leave_policy.pdf, page 3]
# This pattern finds those citations. In plain words:
#   \[        a "["
#   (.+?)     the file name (group 1)
#   , page    the text ", page "
#   (\d+)     the page number (group 2)
#   \]        a "]"
# Example: "10 days [leave_policy.pdf, page 3]" -> [("leave_policy.pdf", "3")]
CITATION_PATTERN = r"\[([^\[\]]+?), page (\d+)\]"

# Ready-made questions shown before the first message (label -> question sent)
SUGGESTIONS = {
    ":material/summarize: Summarize the main points": "Summarize the main points of the documents.",
    ":material/event: Key dates and deadlines": "What are the key dates or deadlines mentioned?",
    ":material/checklist: What should I do first?": "What are the first steps I should take?",
}


def show_sources(answer):
    """Show each citation in the answer as a small page-tab badge under it."""
    sources = []
    for file_name, page in re.findall(CITATION_PATTERN, answer):
        badge = f":primary-badge[:material/bookmark: {file_name} · p. {page}]"
        if badge not in sources:   # skip repeats of the same page
            sources.append(badge)

    if sources:
        # Badges are written with Streamlit's markdown syntax, so no HTML is needed
        st.markdown("Sources  " + " ".join(sources))


def ask_api(question):
    """Send the question to POST /chat and return the answer text."""
    try:
        response = requests.post(f"{API_URL}/chat", json={"question": question}, timeout=120)
    except requests.ConnectionError:
        return "⚠️ Can't reach the API. Start it first: `uvicorn app.main:app --reload`"

    if response.status_code != 200:
        return f"⚠️ Something went wrong (error {response.status_code}). Please try again."
    return response.json()["answer"]


def type_out(text):
    """
    Give the answer back one word at a time, with a tiny pause between words.
    st.write_stream() shows each piece as it arrives, so it looks like typing.

    (The API sends the whole answer at once; this only makes it LOOK typed.)
    Example: "You get 10 days" -> "You ", "get ", "10 ", "days "
    """
    for word in text.split(" "):
        yield word + " "
        time.sleep(0.03)


def show_user_message(text, key):
    """
    Draw one user question as a grey bubble on the RIGHT side.

    Outer container: a row that pushes its content to the right.
    Inner container: only as wide as the text (width="content"). Its key gives it
                     the CSS class "st-key-user_msg_...", which our CSS turns into a bubble.
    key must be different for every message, e.g. "user_msg_0", "user_msg_2"...
    """
    with st.container(horizontal=True, horizontal_alignment="right"):
        with st.container(key=key, width="content"):
            st.markdown(text)


# ---------------------------------------------------------------------------
# Main area: the chat
# ---------------------------------------------------------------------------
# The input box is pinned to the bottom of the page.
# submit_mode="disable" greys it out while an answer is being made,
# so the user can't send a second question in the middle.
# key="chat_input" gives it the CSS class "st-key-chat_input" (used to style the send button).
question = st.chat_input("Ask about your documents...", key="chat_input", submit_mode="disable")

# Page footer: st.bottom is the area pinned to the bottom of the page (where the chat
# input lives). Anything added to it AFTER the chat input appears just below it.
st.bottom.caption(
    ":material/info: PageWise can make mistakes. Check the cited pages for anything important."
)

# Before the first message: show the start screen and the ready-made questions.
# st.empty() is a placeholder we can wipe, so all of it disappears
# the moment a question is asked (instead of staying above the answer).
if not st.session_state.messages:
    welcome = st.empty()
    with welcome.container():
        # A big centered greeting in the middle of the empty page
        st.space("large")
        st.title("What do you want to know?", text_alignment="center")
        st.markdown(
            ":gray[Ask your documents anything. Every answer comes with its page number.]",
            text_alignment="center",
        )
        st.space("small")

        # The upload card in the center (only before the first upload)
        if is_start_screen:
            with st.container(border=True):
                st.markdown("**:material/upload_file: Add your first document**")
                upload_box("upload_center")
            st.space("small")

        # The ready-made questions, centered under the card
        with st.container(horizontal=True, horizontal_alignment="center"):
            picked = st.pills("Try asking", list(SUGGESTIONS.keys()), label_visibility="collapsed")

    if picked:
        question = SUGGESTIONS[picked]
    if question:
        welcome.empty()

# Draw the whole conversation so far (remember: the file re-runs on every message).
# enumerate() gives each message a number (0, 1, 2...), used to make a unique bubble key.
for number, message in enumerate(st.session_state.messages):
    if message["role"] == "user":
        show_user_message(message["content"], key=f"user_msg_{number}")
    else:
        # Answers are plain text on the page, with no bubble
        st.markdown(message["content"])
        show_sources(message["content"])

# A new question: show it, get the answer, show that, and save both in the history
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    show_user_message(question, key=f"user_msg_{len(st.session_state.messages) - 1}")

    # The small loader: a shimmering line while we wait for the API.
    # st.empty() is a placeholder, so we can remove the line when the answer arrives.
    loader = st.empty()
    loader.markdown(":material/auto_stories: :shimmer[Turning pages...]")
    answer = ask_api(question)
    loader.empty()

    # Type the answer out word by word, with a blinking-style cursor at the end
    st.write_stream(type_out(answer), cursor=":primary[▍]")
    show_sources(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})

    # Re-run once, so the sidebar updates too (the upload box moves there after the first question)
    st.rerun()
