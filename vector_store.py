import hashlib
import chromadb
from config import CHROMA_DB_DIR, COLLECTION_NAME
from ingest import load_chunks
from embeddings import embed_texts

def get_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
    return client.get_or_create_collection(name=COLLECTION_NAME)

def rebuild_vector_store():
    chunks = load_chunks()
    if not chunks:
        raise RuntimeError("No supported documents found in the documents folder.")

    client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(name=COLLECTION_NAME)

    texts = [chunk.page_content for chunk in chunks]
    vectors = embed_texts(texts)
    ids = []
    metadatas = []
    for i, chunk in enumerate(chunks):
        source = str(chunk.metadata.get("source", "unknown"))
        page = str(chunk.metadata.get("page", ""))
        digest = hashlib.sha1(f"{source}|{page}|{i}".encode()).hexdigest()
        ids.append(digest)
        # Chroma metadata values must be simple types
        metadata = {k: v for k, v in chunk.metadata.items()
                    if isinstance(v, (str, int, float, bool))}
        metadatas.append(metadata)

    collection.add(
        ids=ids,
        documents=texts,
        embeddings=vectors.tolist(),
        metadatas=metadatas
    )
    print(f"Vector store rebuilt. Stored {collection.count()} chunks.")
    return collection.count()

if __name__ == "__main__":
    rebuild_vector_store()
