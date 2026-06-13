from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from study_assistant.config import CHROMA_DIR, DATA_DIR, embeddings


# 2. Load text files
loader = DirectoryLoader(
    path=str(DATA_DIR),
    glob="**/*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"},
)

documents = loader.load()

print(f"Loaded {len(documents)} document(s).")


# 3. Split documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
)

docs = text_splitter.split_documents(documents)

print(f"Created {len(docs)} chunk(s).")

# 4. Store chunks in ChromaDB
db = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    collection_name="study_notes",
    persist_directory=str(CHROMA_DIR),
)

print("Documents successfully stored in ChromaDB!")