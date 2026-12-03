import re

from app.config import TOP_K
from app.store import get_embedder, get_collection


def retrieve(question, top_k=TOP_K, sources=None):
    """Find the chunks most similar to the question.

    sources: optional list of file names. If given, only chunks from
    those files are searched.
    """
    collection = get_collection()

    where = {"source": {"$in": sources}} if sources else None
    if where:
        matching = len(collection.get(where=where, include=[])["ids"])
    else:
        matching = collection.count()
    if matching == 0:
        return []

    query_embedding = get_embedder().encode([question]).tolist()
    res = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, matching),
        where=where,
    )

    results = []
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        results.append({
            "text": doc,
            "source": meta["source"],
            "page": meta["page"],
            "score": round(1 - dist, 3),  # higher = more similar
        })
    return results


def _reading_order(item):
    """Sort key from ids like 'file.pdf-p3-c1': page number, then chunk number."""
    m = re.search(r"-p(\d+)-c(\d+)$", item[0])
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def retrieve_overview(source, max_chunks=12):
    """Chunks sampled evenly across ONE document, in reading order.

    Used for 'summarize' / 'key points' questions, where similarity search
    is the wrong tool because the question matches no particular passage.
    """
    res = get_collection().get(
        where={"source": source}, include=["documents", "metadatas"]
    )
    items = sorted(zip(res["ids"], res["documents"], res["metadatas"]),
                   key=_reading_order)
    if not items:
        return []

    if len(items) > max_chunks:
        step = (len(items) - 1) / (max_chunks - 1)
        items = [items[round(i * step)] for i in range(max_chunks)]

    return [
        {"text": doc, "source": meta["source"], "page": meta["page"], "score": None}
        for _, doc, meta in items
    ]


if __name__ == "__main__":
    # Run: python -m app.retrieve   (debug retrieval on its own)
    q = input("Question: ")
    for r in retrieve(q):
        print(f"\n[{r['source']} p{r['page']}] score={r['score']}")
        print(r["text"][:300])