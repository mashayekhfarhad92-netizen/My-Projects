from pathlib import Path
from typing import Literal, TypedDict, Annotated
import operator

from langgraph.graph import StateGraph, START, END
from langchain_core.documents import Document

from src.Cli import get_quetion_from_user
from src.rag_chain import answer_with_rag
from src.config import check_model, chat_model
from src.retriever import retrieve_docs


class AgentState(TypedDict):
    question: str
    original_question: str
    answer: str
    documents: list[Document]
    attempts: int
    rewritten_question: str | None
    route: str | None
    evaluation: str | None
    sources: list[str]
    chat_history: Annotated[list[dict[str, str]], operator.add]


MAX_ATTEMPTS = 2


def retrieve(state: AgentState) -> dict:
    """Retrieve relevant documents from ChromaDB."""

    print("Retrieve node running...")

    docs = retrieve_docs(state["question"])

    sources = [
        doc.metadata.get("file_name", doc.metadata.get("source", "Unknown"))
        for doc in docs
    ]

    sources = list(dict.fromkeys(sources))

    print(f"Retrieved {len(docs)} document(s).")
    print("Sources:", sources)

    return {
        "documents": docs,
        "sources": sources,
    }


def route_after_retrieve(state: AgentState) -> Literal["rag", "direct"]:
    """Decide whether to answer with RAG or directly."""

    if len(state["documents"]) > 0:
        return "rag"

    return "direct"


def rag_answer(state: AgentState) -> dict:
    """Generate an answer using retrieved documents."""

    print("RAG answer node running...")

    answer = answer_with_rag(
        state["question"],
        state["documents"],
    )

    return {
        "answer": answer,
        "route": "rag",
    }


def direct_answer(state: AgentState) -> dict:
    """Generate a direct answer if no documents were retrieved."""

    print("Direct answer node running...")

    chat_history = state.get("chat_history", [])

    history_text = "\n\n".join(
        f"User: {item['question']}\nAssistant: {item['answer']}"
        for item in chat_history[-5:]
    )

    response = chat_model.invoke(
        f"""
You are a helpful assistant.

Use the chat history if it helps.

If you do not know the answer, say:
"I don't know."

Chat history:
{history_text}

Current question:
{state["question"]}
"""
    )

    return {
        "answer": response.content,
        "documents": [],
        "sources": [],
        "route": "direct",
    }


def grade_answer(state: AgentState) -> dict:
    """Check whether the answer is useful."""

    print("Grade answer node running...")

    prompt = f"""
You are an answer checker.

Evaluate whether the answer correctly answers the user's original question.

Return exactly one of these words:
useful
not_useful

Original question:
{state["original_question"]}

Current question:
{state["question"]}

Answer:
{state["answer"]}
"""

    response = check_model.invoke(prompt)
    evaluation = response.content.strip().lower()

    if evaluation != "useful":
        evaluation = "not_useful"

    print(f"Evaluation: {evaluation}")

    return {
        "evaluation": evaluation,
    }


def route_after_grade(state: AgentState) -> Literal["end", "rewrite", "fallback"]:
    """Decide whether to finish, rewrite, or fallback to direct LLM."""

    if state["evaluation"] == "useful":
        return "end"

    if state["attempts"] >= MAX_ATTEMPTS:
        return "fallback"

    return "rewrite"


def rewrite_question(state: AgentState) -> dict:
    """Rewrite the question and try retrieval again."""

    print("Rewrite question node running...")

    prompt = f"""
Rewrite the question in a clearer and more searchable way.

Question:
{state["question"]}
"""

    response = check_model.invoke(prompt)
    rewritten_question = response.content.strip()

    print(f"Rewritten question: {rewritten_question}")

    return {
        "question": rewritten_question,
        "rewritten_question": rewritten_question,
        "attempts": state["attempts"] + 1,
    }


def fallback_answer(state: AgentState) -> dict:
    """Use direct LLM answer after RAG/rewrite attempts fail."""

    print("Fallback direct answer node running...")

    chat_history = state.get("chat_history", [])

    history_text = "\n\n".join(
        f"User: {item['question']}\nAssistant: {item['answer']}"
        for item in chat_history[-5:]
    )

    response = chat_model.invoke(
        f"""
You are a helpful assistant.

The retrieval answer was not useful.
Answer the user's original question directly.

If you do not know the answer, say:
"I don't know."

Chat history:
{history_text}

Original question:
{state["original_question"]}
"""
    )

    return {
        "answer": response.content,
        "documents": [],
        "sources": [],
        "route": "fallback",
    }


def save_history(state: AgentState) -> dict:
    """Save the final original question and final answer to chat history."""

    return {
        "chat_history": [
            {
                "question": state["original_question"],
                "answer": state["answer"],
            }
        ]
    }


graph = StateGraph(AgentState)

graph.add_node("retrieve", retrieve)
graph.add_node("rag_answer", rag_answer)
graph.add_node("direct_answer", direct_answer)
graph.add_node("grade_answer", grade_answer)
graph.add_node("rewrite_question", rewrite_question)
graph.add_node("fallback_answer", fallback_answer)
graph.add_node("save_history", save_history)

graph.add_edge(START, "retrieve")

graph.add_conditional_edges(
    "retrieve",
    route_after_retrieve,
    {
        "rag": "rag_answer",
        "direct": "direct_answer",
    },
)

graph.add_edge("rag_answer", "grade_answer")
graph.add_edge("direct_answer", "grade_answer")

graph.add_conditional_edges(
    "grade_answer",
    route_after_grade,
    {
        "end": "save_history",
        "rewrite": "rewrite_question",
        "fallback": "fallback_answer",
    },
)

graph.add_edge("rewrite_question", "retrieve")
graph.add_edge("fallback_answer", "save_history")
graph.add_edge("save_history", END)

app = graph.compile()


if __name__ == "__main__":
    question = get_quetion_from_user()

    result = app.invoke(
        {
            "question": question,
            "original_question": question,
            "answer": "",
            "documents": [],
            "attempts": 0,
            "rewritten_question": None,
            "route": None,
            "evaluation": None,
            "sources": [],
            "chat_history": [],
        }
    )

    print("\nFinal answer:")
    print(result["answer"])

    if result["sources"]:
        print("\nSources:")
        for source in result["sources"]:
            print(f"- {source}")

    print(f"\nRoute used: {result['route']}")

    png = app.get_graph().draw_mermaid_png()
    Path("graph.png").write_bytes(png)

    print("\nGraph image saved to graph.png")