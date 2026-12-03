import re

from openai import OpenAI

from app.config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL
from app.retrieve import retrieve, retrieve_overview
from app.store import get_collection

client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)

NOT_FOUND = "NOT_FOUND"  # the model replies with this when the context has no answer

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions using ONLY the "
    "provided context. If the answer is not in the context, reply with "
    f"exactly the single word {NOT_FOUND} and nothing else. "
    "Mention the source file and page number for the facts you use. "
    "Format the answer as plain text: short paragraphs, and lists as lines "
    "starting with '- '. Do not use HTML tags such as <br>, and do not use tables."
)

# Questions that ask about the WHOLE document, not one passage
OVERVIEW_HINTS = (
    "summar", "key point", "main topic", "overview", "outline",
    "what is this document about", "what is the document about",
    "what is this pdf about", "tl;dr", "tldr",
)


def is_overview(question):
    q = question.lower()
    return any(h in q for h in OVERVIEW_HINTS)


def clean_answer(text):
    """Tidy the model's text: no HTML breaks, no stray blank lines."""
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"[ \t]+\n", "\n", text)      # trailing spaces
    text = re.sub(r"\n{3,}", "\n\n", text)      # max one blank line
    return text.strip()


def clean_sources(chunks):
    """Source snippets as one tidy line of text (PDF line breaks removed)."""
    return [{**c, "text": " ".join(c["text"].split())} for c in chunks]


def _result(question, text, sources, found, searched_in):
    """One response shape for every case."""
    return {
        "question": question,
        "answer": text,
        "found": found,                 # False when nothing useful was found
        "searched_in": searched_in,     # list of file names, or ["all documents"]
        "sources": sources,
    }


def answer(question, sources=None):
    overview = is_overview(question)
    sources = sources or None  # [] means "no filter"

    indexed = {m["source"] for m in get_collection().get(include=["metadatas"])["metadatas"]}
    if not indexed:
        return _result(question, "No documents are indexed yet. Please upload a file first.",
                       [], False, [])

    if sources:
        missing = [s for s in sources if s not in indexed]
        if len(missing) == len(sources):
            names = ", ".join(sorted(indexed))
            return _result(
                question,
                f"The document you selected ({', '.join(missing)}) isn't indexed. "
                f"Available documents: {names}.",
                [], False, sources)
    searched_in = sources or ["all documents"]
    scope_text = ", ".join(searched_in) if sources else "your documents"

    # Summaries only make sense for one document at a time
    if overview and not (sources and len(sources) == 1):
        if len(indexed) == 1:           # only one document exists: use it
            sources = list(indexed)
            searched_in = sources
            scope_text = sources[0]
        else:
            names = ", ".join(sorted(indexed))
            return _result(
                question,
                "To summarize or list key points, please choose one document "
                "(in the sidebar, or send it in \"sources\" when using the API). "
                f"Available documents: {names}.",
                [], False, searched_in)

    if overview:
        chunks = retrieve_overview(sources[0])
        intro = ("These excerpts are sampled from across the whole document, "
                 "in reading order.\n\n")
    else:
        chunks = retrieve(question, sources=sources)
        intro = ""

    if not chunks:
        return _result(question,
                       f"No content found in {scope_text}. Try selecting a different document.",
                       [], False, searched_in)

    context = "\n\n".join(
        f"[{c['source']} - page {c['page']}]\n{c['text']}" for c in chunks
    )

    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            temperature=0.1,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"{intro}Context:\n{context}\n\nQuestion: {question}",
                },
            ],
        )
        text = (response.choices[0].message.content or "").strip()
    except Exception as e:
        return _result(question, f"The AI service had a problem ({type(e).__name__}). "
                                 "Please try again in a moment.", [], False, searched_in)

    if not text or NOT_FOUND in text.upper().replace(" ", "_"):
        return _result(
            question,
            f"I couldn't find an answer to that in {scope_text}. "
            "Try rephrasing your question, or select a different document.",
            [], False, searched_in)

    return _result(question, clean_answer(text), clean_sources(chunks), True, searched_in)


if __name__ == "__main__":
    q = input("Question: ")
    result = answer(q)
    print("\nANSWER:\n", result["answer"])
    print("FOUND:", result["found"])
    print("\nSOURCES:")
    for s in result["sources"]:
        print(f"- {s['source']} p{s['page']} (score {s['score']})")