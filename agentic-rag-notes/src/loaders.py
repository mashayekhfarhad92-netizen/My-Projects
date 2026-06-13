from langchain_community.document_loaders import DirectoryLoader, TextLoader
from src.config import DATA_DIR
from langchain_core.documents import Document
from pathlib import Path

def load_markdown_documents() -> list[Document]:
    # 2. Load text files
    loader = DirectoryLoader(
        path=str(DATA_DIR),
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )

    documents = loader.load()
    for doc in documents:
        source_path=Path(doc.metadata["source"])
        doc.metadata["file_name"]=source_path.name
        doc.metadata["file_path"]=str(source_path)
    
    return documents


if __name__ == "__main__":
    documents = load_markdown_documents()
    print(f"Loaded {len(documents)} document(s).")

    if documents:
        print("First document metadata:")
        print(documents[0].metadata)