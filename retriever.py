from vector_store import get_collection
from embeddings import embed_query
from config import TOP_K

def search_documents(query, top_k=TOP_K):
    collection = get_collection()
    if collection.count() == 0:
        raise RuntimeError("Vector database is empty. Run vector_store.py first.")

    results = collection.query(
        query_embeddings=[embed_query(query)],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )
    hits = []
    for i, text in enumerate(results["documents"][0]):
        hits.append({
            "text": text,
            "metadata": results["metadatas"][0][i] or {},
            "distance": results["distances"][0][i]
        })
    return hits

def format_context(hits):
    parts = []
    for i, hit in enumerate(hits, 1):
        source = hit["metadata"].get("source", "Unknown source")
        page = hit["metadata"].get("page")
        page_info = f", page {page + 1}" if isinstance(page, int) else ""
        parts.append(f"[Source {i}: {source}{page_info}]\n{hit['text']}")
    return "\n\n".join(parts)
