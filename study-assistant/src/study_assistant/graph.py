from langgraph.graph import StateGraph, START, END
from IPython.display import display, Image
import os
from study_assistant.node import AgentState, check_relevance, fallback_answer, generate_answer, retrieve_documents


def route_after_relevance_check(state: AgentState) -> str:
    if state["is_relevant"]:
        return "generate_answer"
    return "fallback_answer"

graph = StateGraph(AgentState)
graph.add_node("retrieve_documents", retrieve_documents)
graph.add_node("check_relevance", check_relevance)
graph.add_node("generate_answer", generate_answer)
graph.add_node("fallback_answer", fallback_answer) 
graph.add_edge(START, "retrieve_documents")
graph.add_edge("retrieve_documents", "check_relevance")
graph.add_conditional_edges("check_relevance", route_after_relevance_check, {
        "generate_answer": "generate_answer",
        "fallback_answer": "fallback_answer"
})
graph.add_edge("generate_answer", END)
graph.add_edge("fallback_answer", END)
app = graph.compile()

if __name__ == "__main__":
    png = app.get_graph().draw_mermaid_png()

    with open("graph.png", "wb") as f:
        f.write(png)

    print("Graph image saved as graph.png")