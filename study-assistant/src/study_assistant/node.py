from langchain_openai import ChatOpenAI
from study_assistant.retriever import retrieve_docs
from study_assistant.state import AgentState


llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


def retrieve_documents(state: AgentState) -> AgentState:
    question = state["question"]
    documents = retrieve_docs(question)

    state["documents"] = documents
    state["source"] = [
        doc.metadata.get("source", "Unknown")
        for doc in documents
    ]

    return state


def check_relevance(state: AgentState) -> AgentState:
    """Check if the retrieved documents are relevant to the question."""

    question = state["question"]
    documents = state.get("documents", [])

    if not documents:
        state["is_relevant"] = False
        print("Relevance check: False")
        return state

    context = "\n\n".join(
        f"Document {i + 1}:\n{doc.page_content}"
        for i, doc in enumerate(documents)
    )

    messages = [
        (
            "system",
            "You are a relevance checker. "
            "Decide whether the retrieved documents are relevant to the user's question. "
            "Reply with only True or False."
        ),
        (
            "human",
            f"""
Question:
{question}

Retrieved documents:
{context}

Are the retrieved documents relevant to the question?
Reply only True or False.
"""
        ),
    ]

    response = llm.invoke(messages)

    answer = response.content.strip().lower()
    check = answer.startswith("true")

    print(f"Relevance check: {check}")
    state["is_relevant"] = check
    return state


def generate_answer(state: AgentState) -> AgentState:
    question = state["question"]
    documents = state["documents"]

    context = "\n\n".join(doc.page_content for doc in documents)

    chat_history = state.get("chat_history", [])

    history_text = "\n\n".join(
        f"User: {item['question']}\nAssistant: {item['answer']}"
        for item in chat_history[-5:]
    )

    prompt = f"""
You are a helpful study assistant.

Use the conversation history only for context.
Use the retrieved documents as the main source of truth.

If the documents do not contain the answer, say:
"I don't know from the provided documents."

Conversation history:
{history_text}

Retrieved context:
{context}

Current question:
{question}
"""

    response = llm.invoke(prompt)

    answer = response.content

    state["answer"] = answer

    state["chat_history"] = chat_history + [
        {
            "question": question,
            "answer": answer,
        }
    ]

    return state


def fallback_answer(state: AgentState) -> AgentState:
    state["answer"] = "I don't know from the provided documents."
    return state