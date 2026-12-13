from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import DOCUMENTS_DIR, CHUNK_SIZE, CHUNK_OVERLAP, SUPPORTED_EXTENSIONS

def load_documents():
    documents = []
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)

    for path in sorted(DOCUMENTS_DIR.iterdir()):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        try:
            if path.suffix.lower() == ".pdf":
                loader = PyPDFLoader(str(path))
            elif path.suffix.lower() == ".docx":
                loader = Docx2txtLoader(str(path))
            else:
                loader = TextLoader(str(path), encoding="utf-8")
            docs = loader.load()
            for doc in docs:
                doc.metadata["source"] = path.name
            documents.extend(docs)
            print(f"Loaded: {path.name} ({len(docs)} page/document items)")
        except Exception as exc:
            print(f"Could not load {path.name}: {exc}")

    return documents

def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    return splitter.split_documents(documents)

def load_chunks():
    docs = load_documents()
    chunks = split_documents(docs)
    print(f"Documents: {len(docs)} | Chunks: {len(chunks)}")
    return chunks

if __name__ == "__main__":
    chunks = load_chunks()
    for i, chunk in enumerate(chunks[:3], 1):
        print(f"\nChunk {i} | {chunk.metadata}\n{chunk.page_content[:250]}")
