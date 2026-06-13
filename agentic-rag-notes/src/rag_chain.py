from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from src.config import chat_model


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def answer_with_rag(question: str, documents: list[Document]) -> str:
    context = format_docs(documents)

    prompt = ChatPromptTemplate.from_template(
        """
You are a helpful assistant.

Answer the question using only the context below.
If the answer is not in the context, say:
"I don't know based on the provided notes."

Context:
{context}

Question:
{question}

Answer:
"""
    )

    chain = prompt | chat_model

    response = chain.invoke(
        {
            "context": context,
            "question": question,
        }
    )

    return response.content


if __name__ == "__main__":
    print("RAG chain file is running...")

    question = input("Enter your question: ")

    print("This file is only for testing the chain.")
    print("Use src.graph for the full app.")