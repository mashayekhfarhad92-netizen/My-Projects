from langchain_chroma import Chroma
from langchain_core.documents import Document
from src.config import CHROMA_DIR, embeddings, collection_name


def load_vector_store():
    vectorstore = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
        collection_name=collection_name,
    )
    return vectorstore


def retrieve_docs(question: str) -> list[Document]:
    vectorstore = load_vector_store()

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3},
    )

    docs = retriever.invoke(question)
    return docs


if __name__ == "__main__":
    print("Retriever file is running...")

    results = retrieve_docs("What is Langgraph?")

    for i, doc in enumerate(results, start=1):
        print(f"\n--- Result {i} ---")
        print(doc.page_content)
        print("Source:", doc.metadata.get("file_name", doc.metadata.get("source", "Unknown")))