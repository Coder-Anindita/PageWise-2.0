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
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

import requests
import streamlit as st

# Where our FastAPI server is running
API_URL = "http://127.0.0.1:8000"

# The same limits as in app/core/config.py. The API checks them too;
# here they only let the page say it earlier.
MAX_UPLOAD_MB = 20
MAX_QUESTION_LENGTH = 2000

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

    /* The Delete buttons in the pop-ups (their keys start with "confirm_delete"): red with white text.
       (Our theme's main colour is off-white, so the white text could not be read.) */
    [class*="st-key-confirm_delete"] button {
        background: #C62828;
        border-color: #C62828;
        color: #FFFFFF;
    }
    [class*="st-key-confirm_delete"] button:hover {
        background: #A31F1F;        /* a bit darker when the mouse is on it */
        border-color: #A31F1F;
        color: #FFFFFF;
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

# ---------------------------------------------------------------------------
# Conversations and documents: loaded through the API
# ---------------------------------------------------------------------------
def load(path):
    """Send a GET request to the API and return the JSON. None if something went wrong."""
    try:
        response = requests.get(f"{API_URL}{path}", timeout=30)
    except requests.RequestException:
        return None
    return response.json() if response.status_code == 200 else None


def api_is_online():
    """Ask GET /health. True if the FastAPI server answers, False if it doesn't."""
    try:
        return requests.get(f"{API_URL}/health", timeout=2).status_code == 200
    except requests.RequestException:   # any network problem (not running, timeout...)
        return False


# This block runs when the page is opened or refreshed. A refresh clears st.session_state,
# but the URL stays the same. So we keep the id of the open conversation in the URL
# (http://localhost:8501/?chat=3f2b8c1e-...) and use it to load the messages again.
if "thread_id" not in st.session_state:
    with st.spinner("Loading your conversations..."):
        chats = load("/chats")
        documents = load("/documents")
        messages = load(f"/chats/{st.query_params['chat']}/messages") if "chat" in st.query_params else []

    if chats is None or documents is None or messages is None:
        if api_is_online():   # the API runs, so the problem is Qdrant or the database
            st.error("Can't load your conversations and documents right now. "
                     "Wait a minute, then refresh this page.")
        else:
            st.error("Can't load your conversations and documents. Start the API "
                     "(`uvicorn app.main:app --reload`), then refresh this page.")
        st.stop()

    st.session_state.chats = chats         # the sidebar list: [{"id": "...", "title": "..."}, ...]
    st.session_state.documents = documents # the library: [{"source": "leave_policy.pdf", "chunks": 6}, ...]
    st.session_state.messages = messages   # the open chat: [{"role": "user", "content": "..."}, ...]
    # Continue the conversation from the URL, or start a new one with a new random id
    st.session_state.thread_id = st.query_params["chat"] if messages else str(uuid4())

# Keep the URL up to date. A new conversation gets its id in the URL after the first question.
if st.session_state.messages:
    st.query_params["chat"] = st.session_state.thread_id
else:
    st.query_params.clear()


def refresh_chats():
    """Get the conversation list again. Keeps the old list if the API doesn't answer."""
    chats = load("/chats")
    if chats is not None:
        st.session_state.chats = chats


def refresh_documents():
    """Get the document list again. Keeps the old list if the API doesn't answer."""
    documents = load("/documents")
    if documents is not None:
        st.session_state.documents = documents


# ---------------------------------------------------------------------------
# Upload box: drawn in the CENTER at the start, then in the SIDEBAR
# ---------------------------------------------------------------------------
def upload_box(key):
    """
    A file picker + "Add to library" button that sends the file to POST /documents.

    key -> a unique name for the widgets. The center box and the sidebar box get
           different keys, so the sidebar one starts empty after the move.
    """
    uploaded_file = st.file_uploader(
        "Add a PDF or Markdown file", type=["pdf", "md"], key=key, max_upload_size=MAX_UPLOAD_MB
    )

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
        refresh_documents()
        st.toast(f"Added {summary['source']}", icon=":material/check_circle:")
        # Re-run the page right away, so the upload box moves from the center to the sidebar
        st.rerun()
    elif response.status_code in (400, 413, 503):
        # Our own error (a bad file type, no readable text, too big, or OpenAI/Qdrant is down):
        # the API sends it as JSON {"detail": "..."}
        st.error(response.json()["detail"])
    else:
        # Any other error (like a 500 crash) comes back as plain text, NOT JSON,
        # so we must not call response.json() here. The real reason is in the API terminal.
        st.error(f"Upload failed (error {response.status_code}). Check the uvicorn terminal for details.")


# The start screen (big upload card in the center) shows only until the user
# uploads a file or asks a question. After that, the upload box lives in the sidebar.
is_start_screen = not st.session_state.documents and not st.session_state.messages


# ---------------------------------------------------------------------------
# Sidebar: conversations and the Library
# ---------------------------------------------------------------------------
def new_chat():
    """Start a fresh conversation (the uploaded documents stay in the library)."""
    st.session_state.messages = []
    st.session_state.thread_id = str(uuid4())   # a new id -> the API starts with an empty memory


def open_chat(chat_id):
    """Switch to a saved conversation."""
    messages = load(f"/chats/{chat_id}/messages")
    if messages is None:
        st.error("Can't open this conversation. Is the API running?")
        return
    st.session_state.messages = messages
    st.session_state.thread_id = chat_id


# @st.dialog -> calling this function opens a pop-up window with these elements inside
@st.dialog("Delete document?")
def confirm_delete(file_name):
    """Ask first, then send DELETE /documents/{file_name}."""
    st.markdown(f"**{file_name}** will be removed, and PageWise can't use it for new answers. "
                "You can't undo this.")

    if st.button("Delete", type="primary", key="confirm_delete_button"):
        try:
            # quote() makes the name safe for a URL: "my notes.pdf" -> "my%20notes.pdf"
            response = requests.delete(f"{API_URL}/documents/{quote(file_name)}", timeout=60)
        except requests.RequestException:
            st.error("Can't reach the API. The document was not deleted.")
            return

        if response.status_code == 503:   # Qdrant is down
            st.error(response.json()["detail"])
            return
        # 404 = it was already gone (deleted in another tab), so we only refresh the list
        if response.status_code not in (200, 404):
            st.error(f"Delete failed (error {response.status_code}). Please try again.")
            return
        refresh_documents()
        st.rerun()   # closes the pop-up and draws the new list


@st.dialog("Rename conversation")
def rename_chat(chat):
    """Ask for a new title, then send PATCH /chats/{id}."""
    # st.form -> pressing Enter in the text box also saves
    with st.form("rename_form", border=False):
        title = st.text_input("Title", value=chat["title"], max_chars=60).strip()
        saved = st.form_submit_button("Save")

    if saved and not title:
        st.error("The title can't be empty.")
    elif saved:
        try:
            response = requests.patch(f"{API_URL}/chats/{chat['id']}", json={"title": title}, timeout=30)
        except requests.RequestException:
            st.error("Can't reach the API. The title was not changed.")
            return
        if response.status_code not in (200, 404):   # 404 = already deleted in another tab
            st.error(f"Rename failed (error {response.status_code}). Please try again.")
            return
        refresh_chats()
        st.rerun()


@st.dialog("Delete conversation?")
def confirm_delete_chat(chat):
    """Ask first, then send DELETE /chats/{id}."""
    st.markdown(f"**{chat['title']}** and all its messages will be deleted. You can't undo this.")

    if st.button("Delete", type="primary", key="confirm_delete_chat_button"):
        try:
            response = requests.delete(f"{API_URL}/chats/{chat['id']}", timeout=30)
        except requests.RequestException:
            st.error("Can't reach the API. The conversation was not deleted.")
            return
        if response.status_code not in (204, 404):
            st.error(f"Delete failed (error {response.status_code}). Please try again.")
            return
        if chat["id"] == st.session_state.thread_id:
            new_chat()   # the open conversation is gone, so show an empty one
        refresh_chats()
        st.rerun()


# Which pop-up to open, chosen in the sidebar below
document_to_delete = None
chat_to_rename = None
chat_to_delete = None

# The sidebar is one tall container (key="sidebar_body") with exactly two parts inside:
# the top part and the footer. Our CSS pushes them apart, so the footer sits at the bottom.
with st.sidebar, st.container(key="sidebar_body"):
    # Part 1: the top
    with st.container():
        st.button("New chat", icon=":material/edit_square:", width="stretch", on_click=new_chat)
        st.space("small")

        if not is_start_screen:
            upload_box("upload_sidebar")

        # One row per conversation, newest first: the title (bold = open) and a small menu.
        st.caption("Your conversations")
        if not st.session_state.chats:
            st.caption("Nothing yet.")
        with st.container(gap=None):
            for chat in st.session_state.chats:
                is_open = chat["id"] == st.session_state.thread_id
                with st.container(horizontal=True, vertical_alignment="center", wrap=False):
                    # This inner container takes all the free width, so the menu sits on the right
                    with st.container(width="stretch"):
                        st.button(
                            f"**{chat['title']}**" if is_open else chat["title"],
                            key=f"chat_{chat['id']}",
                            type="tertiary",
                            wrap=False,          # a long title ends with "..."
                            on_click=open_chat,
                            args=(chat["id"],),
                        )
                    action = st.menu_button(
                        "", ["Rename", "Delete"], icon=":material/more_vert:", type="tertiary",
                        key=f"menu_{chat['id']}", help="Rename or delete",
                    )
                if action == "Rename":
                    chat_to_rename = chat
                elif action == "Delete":
                    chat_to_delete = chat
        st.space("small")

        # Each document is one row: icon + name and a delete button, with a small grey line under it
        st.caption("Your documents")
        if not st.session_state.documents:
            st.caption("Nothing yet.")
        for doc in st.session_state.documents:
            with st.container(horizontal=True, vertical_alignment="center", wrap=False):
                st.markdown(f":material/description: {doc['source']}", width="stretch")
                if st.button("", icon=":material/delete:", type="tertiary",
                             key=f"delete_{doc['source']}", help=f"Delete {doc['source']}"):
                    document_to_delete = doc["source"]
            st.caption(f"{doc['chunks']} chunks")

    # Part 2: the footer (API status, who made it, and with what)
    with st.container():
        if api_is_online():
            st.badge("API online", icon=":material/check_circle:", color="green")
        else:
            st.badge("API offline", icon=":material/error:", color="red",
                     help="Start it with: uvicorn app.main:app --reload")
        st.caption("Built by Anindita Chakraborty")

# Opened here and not inside the sidebar block, so it appears in the middle of the page
if document_to_delete:
    confirm_delete(document_to_delete)
elif chat_to_rename:
    rename_chat(chat_to_rename)
elif chat_to_delete:
    confirm_delete_chat(chat_to_delete)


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


def stream_answer(question, loader):
    """
    Send the question to POST /chat/stream and yield the answer piece by piece.
    st.write_stream() shows each piece as soon as it arrives.

    loader -> the "Turning pages..." line. We remove it when the first piece arrives.

    Example: "You ", "get ", "10 ", "days ", ...
    """
    answer_started = False
    try:
        # stream=True -> don't wait for the whole answer, let us read it while it arrives.
        # "with" closes the connection when we are done.
        with requests.post(
            f"{API_URL}/chat/stream",
            json={"question": question, "thread_id": st.session_state.thread_id},
            stream=True,
            timeout=120,
        ) as response:
            if response.status_code != 200:
                loader.empty()
                yield f"⚠️ Something went wrong (error {response.status_code}). Please try again."
                return

            # chunk_size=None      -> give us each piece as it comes, whatever its size
            # decode_unicode=True  -> give us text, not bytes
            for piece in response.iter_content(chunk_size=None, decode_unicode=True):
                loader.empty()
                answer_started = True
                yield piece

    except requests.RequestException:   # the API is off, or the connection broke
        loader.empty()
        if answer_started:
            yield "\n\n⚠️ The connection was lost, so this answer is not complete. Please try again."
        elif api_is_online():
            yield "⚠️ Something went wrong while answering. Please try again."
        else:
            yield "⚠️ Can't reach the API. Start it first: `uvicorn app.main:app --reload`"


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
question = st.chat_input(
    "Ask about your documents...", key="chat_input", submit_mode="disable", max_chars=MAX_QUESTION_LENGTH
)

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

    # The small loader: a shimmering line until the first words arrive.
    # st.empty() is a placeholder, so stream_answer() can remove the line.
    loader = st.empty()
    loader.markdown(":material/auto_stories: :shimmer[Turning pages...]")

    # Show the answer while it is being written, with a cursor at the end.
    # When it is finished, write_stream() returns the full text.
    answer = st.write_stream(stream_answer(question, loader), cursor=":primary[▍]")
    show_sources(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})

    # Get the list again: this conversation is new, or it moves to the top.
    refresh_chats()

    # Re-run once, so the sidebar updates too (the upload box moves there after the first question)
    st.rerun()
