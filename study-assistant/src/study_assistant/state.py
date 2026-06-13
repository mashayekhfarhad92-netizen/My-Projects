from typing import Annotated, TypedDict
from langchain_core.documents import Document
import operator

class AgentState(TypedDict):
    question: str
    documents: list[Document] 
    answer: str
    is_relevant: bool
    source: Annotated[list[str], operator.add]
    chat_history: list[dict[str, str]]