from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"
ENV_PATH = BASE_DIR / ".env"

load_dotenv(ENV_PATH)

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
)