from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
import os

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"
ENV_PATH = BASE_DIR / ".env"

load_dotenv(ENV_PATH)

embeddings = OpenAIEmbeddings(
    model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
)
chat_model = ChatOpenAI(model=os.getenv("CHAT_MODEL", "gpt-3.5-turbo"), temperature=0)
collection_name = os.getenv("COLLECTION_NAME", "default")
check_model = ChatOpenAI(model=os.getenv("CHECK_MODEL", "gpt-4o-mini"), temperature=.2)