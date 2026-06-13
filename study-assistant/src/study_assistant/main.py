from study_assistant.graph import app


def running_agent():
    state = {
        "question": "",
        "documents": [],
        "source": [],
        "is_relevant": False,
        "answer": "",
        "chat_history": [],
    }

    print("\n=== RAG AGENT ===")
    print("Type 'exit' to quit.\n")

    while True:
        question = input("Ask a question: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        if not question:
            continue

        state["question"] = question

        result = app.invoke(state)

        print("\n=== ANSWER ===")
        print(result["answer"])

        print("\n=== SOURCES ===")
        #for source in result.get("source", []):
         #   print("-", source)

        # IMPORTANT: save updated state for memory
        state = result


if __name__ == "__main__":
    running_agent()