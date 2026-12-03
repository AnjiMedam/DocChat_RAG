import time

import requests
import streamlit as st

API = "http://127.0.0.1:8000"
ALL_DOCS = "All documents"
POLL_SECONDS = 0.7

st.set_page_config(page_title="DocChat | RAG", page_icon="📄", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 900px;}
    footer {visibility: hidden;}
    .hero {
        padding: 1.2rem 1.5rem; border-radius: 14px; margin-bottom: 1rem;
        background: linear-gradient(135deg, rgba(124,131,253,0.18), rgba(56,189,248,0.10));
        border: 1px solid rgba(124,131,253,0.25);
    }
    .hero h1 {margin: 0; font-size: 2rem;}
    .hero p {margin: 0.3rem 0 0 0; opacity: 0.8;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- helpers ----------
def fmt(seconds):
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds}s"
    return f"{seconds // 60}m {seconds % 60}s"


def api_status():
    """Current indexing job from the backend, or None if unreachable."""
    try:
        r = requests.get(f"{API}/status", timeout=3)
        return r.json() if r.ok else None
    except requests.exceptions.RequestException:
        return None


def backend_state():
    """'online' | 'busy' (alive but working) | 'offline'."""
    try:
        requests.get(f"{API}/status", timeout=2)
        return "online"
    except requests.exceptions.Timeout:
        return "busy"
    except requests.exceptions.RequestException:
        return "offline"


def fetch_documents():
    """Indexed files. Falls back to the last known list if the backend is busy."""
    try:
        r = requests.get(f"{API}/documents", timeout=5)
        if r.ok:
            docs = r.json()["documents"]
            st.session_state.last_docs = docs
            return docs
    except requests.exceptions.RequestException:
        pass
    return st.session_state.get("last_docs", [])


def error_text(resp):
    try:
        return resp.json().get("detail", resp.text)
    except Exception:
        return resp.text


def index_with_progress(uploaded):
    """Start (or attach to) the backend job and show real progress.

    Returns {"ok": bool, "msg": str} when the job ends.
    All temporary widgets are st.empty() placeholders and are cleared at the end.
    """
    info = st.empty()
    bar = st.empty()
    line = st.empty()

    def clear():
        info.empty()
        bar.empty()
        line.empty()

    try:
        job = api_status() or {"state": "idle"}
        same_file = job.get("name") == uploaded.name and job.get("size") == uploaded.size

        if not (same_file and job.get("state") in ("running", "done")):
            try:
                r = requests.post(
                    f"{API}/upload",
                    files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
                    timeout=120,
                )
            except requests.exceptions.ConnectionError:
                return {"ok": False,
                        "msg": "Backend is not running. Start it with: uvicorn app.main:app --reload"}
            except requests.exceptions.RequestException as e:
                return {"ok": False, "msg": f"Upload failed: {type(e).__name__}"}
            if not r.ok:
                return {"ok": False, "msg": error_text(r)}

        info.info("Indexing started. You can remove the file with ✕ to cancel.")

        while True:
            job = api_status()
            if job is None:  # backend briefly unresponsive: keep waiting
                line.write("Waiting for the backend...")
                time.sleep(POLL_SECONDS)
                continue

            state = job.get("state")
            if state == "running":
                total = job.get("total") or 0
                page = job.get("page") or 0
                elapsed = job.get("elapsed", 0)
                if job.get("phase") == "saving":
                    bar.progress(0.97)
                    line.write("Saving to the index...")
                elif total:
                    bar.progress(min(page / total, 0.95))
                    msg = f"Page {page}/{total} · {fmt(elapsed)}"
                    if page >= 2:
                        per_page = elapsed / page
                        left = per_page * (total - page)
                        msg += f" · ~{fmt(left)} left (total ~{fmt(per_page * total)})"
                    else:
                        msg += " · estimating..."
                    line.write(msg)
                else:
                    bar.progress(0.0)
                    line.write("Reading the PDF...")
            elif state == "done":
                return {"ok": True,
                        "msg": f"Indexed in {fmt(job.get('elapsed', 0))} ({job.get('chunks', 0)} chunks)"}
            elif state == "cancelled":
                return {"ok": False, "msg": "Indexing was cancelled."}
            elif state == "error":
                return {"ok": False, "msg": job.get("error") or "Indexing failed."}
            else:  # idle: nothing to wait for
                return {"ok": False, "msg": "Nothing is being indexed."}
            time.sleep(POLL_SECONDS)
    finally:
        clear()


def render_sources(sources):
    with st.expander(f"📚 Sources ({len(sources)})"):
        for s in sources:
            st.markdown(f"**{s['source']}** · page {s['page']}")
            if s.get("score") is not None:
                st.progress(
                    max(0.0, min(float(s["score"]), 1.0)),
                    text=f"Relevance {s['score']:.2f}",
                )
            st.caption(s["text"])
            st.divider()


# ---------- session state ----------
if "indexed" not in st.session_state:
    st.session_state.indexed = {}
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_docs" not in st.session_state:
    st.session_state.last_docs = []


# ---------- sidebar ----------
with st.sidebar:
    st.header("📄 Documents")

    state = backend_state()
    if state == "online":
        st.success("Backend online", icon="🟢")
    elif state == "busy":
        st.warning("Backend is busy, please wait...", icon="🟡")
    else:
        st.error("Backend offline. Run: uvicorn app.main:app --reload", icon="🔴")

    uploaded = st.file_uploader("Upload a PDF", type="pdf")

    if uploaded is None:
        # file removed with ✕ (or page refreshed): stop any running job
        job = api_status()
        if job and job.get("state") == "running":
            try:
                requests.post(f"{API}/cancel", timeout=3)
                st.toast("Indexing cancelled")
            except requests.exceptions.RequestException:
                pass
    else:
        key = f"{uploaded.name}-{uploaded.size}"

        if key not in st.session_state.indexed:
            result = index_with_progress(uploaded)
            if result["ok"]:
                st.session_state["scope"] = uploaded.name  # ask about the new file
                st.session_state.indexed[key] = result
            elif result["msg"] != "Indexing was cancelled.":
                st.session_state.indexed[key] = result
            # cancelled: nothing is stored, so choosing the file again re-indexes it

        res = st.session_state.indexed.get(key)
        if res is not None:
            if res["ok"]:
                st.success(f"{uploaded.name}: {res['msg']}")
            else:
                st.error(res["msg"])
                if st.button("Retry indexing"):
                    del st.session_state.indexed[key]
                    st.rerun()

    # ---- list of every indexed PDF (survives restarts) ----
    docs = fetch_documents()
    names = [d["name"] for d in docs]
    chunk_counts = {d["name"]: d["chunks"] for d in docs}
    options = [ALL_DOCS] + names

    if st.session_state.get("scope") not in options:
        st.session_state["scope"] = names[0] if len(names) == 1 else ALL_DOCS

    def label(option):
        return option if option == ALL_DOCS else f"{option}  ({chunk_counts[option]} chunks)"

    st.subheader("📚 Your documents")
    st.caption("Select the PDF you want to ask about.")
    scope = st.radio(
        "Select a document", options, key="scope", format_func=label,
        label_visibility="collapsed",
    )

    if docs:
        c1, c2 = st.columns(2)
        c1.metric("Documents", len(docs))
        c2.metric("Chunks", sum(d["chunks"] for d in docs))

    st.divider()
    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()


# ---------- main: chat ----------
st.markdown(
    """
    <div class="hero">
        <h1>📄 DocChat</h1>
        <p>Ask questions about your PDFs. Answers come only from the selected document, with sources.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption(f"Searching in: **{scope}**")

if not st.session_state.messages:
    if not names:
        st.info("No documents yet. Upload a PDF in the sidebar to get started.")
    elif scope == ALL_DOCS:
        st.info("Pick a document in the sidebar, or ask a question to search all of them.")
    else:
        st.info(f"Ask anything about **{scope}**. For an overview, type: Summarize this document.")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("scope"):
            st.caption(f"📄 {m['scope']}")
        if m.get("sources"):
            render_sources(m["sources"])

question = st.chat_input("Ask a question about the selected document")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching your documents..."):
            payload = {
                "question": question,
                "sources": None if scope == ALL_DOCS else [scope],
            }
            try:
                r = requests.post(f"{API}/ask", json=payload)
            except requests.exceptions.ConnectionError:
                r = None

        if r is None:
            st.error("Backend is not running. Start it with: uvicorn app.main:app --reload")
            st.session_state.messages.pop()
        elif not r.ok:
            st.error(r.text)
            st.session_state.messages.pop()
        else:
            data = r.json()
            st.markdown(data["answer"])
            st.caption(f"📄 {scope}")
            if data["sources"]:
                render_sources(data["sources"])
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": data["answer"],
                    "sources": data["sources"],
                    "scope": scope,
                }
            )