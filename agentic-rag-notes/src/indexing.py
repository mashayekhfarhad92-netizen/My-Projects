from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from src.config import CHROMA_DIR, embeddings, collection_name
from src.loaders import load_markdown_documents


def index_documents():
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100,
    )

    documents = load_markdown_documents()
    docs = text_splitter.split_documents(documents)

    print(f"Created {len(docs)} chunk(s).")

    db = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=str(CHROMA_DIR),
    )

    print("Documents successfully stored in ChromaDB!")

    return db


if __name__ == "__main__":
    index_documents()