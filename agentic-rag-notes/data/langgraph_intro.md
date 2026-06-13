# LangGraph Introduction

LangGraph is a framework for building stateful applications with language models. It is especially useful when an application needs more than one simple model call. Many AI apps are workflows: they receive input, make a decision, call tools, update state, branch into different paths, and eventually produce an answer. LangGraph helps organize this logic as a graph.

A graph is made of nodes and edges. A node is a function that performs one step of the workflow. For example, one node might decide whether retrieval is needed, another node might retrieve documents, another might grade the documents, and another might generate the final answer. Edges define the path between nodes. Some edges are direct, while others are conditional. Conditional edges allow the graph to choose the next step based on the current state.

The central idea in LangGraph is state. State is usually represented as a typed dictionary or a Pydantic model. It stores values that need to move through the workflow, such as the user question, retrieved documents, rewritten question, model answer, and source list. Each node reads from the state and returns updates to the state.

LangGraph is a good fit for agentic RAG because agentic RAG is not just a straight pipeline. The system may need to ask: Should I retrieve documents? Are these documents relevant? Should I rewrite the question? Do I have enough context to answer? A graph makes these decisions easier to represent and debug.

Another useful feature is checkpointing. A checkpointer can save the state of the graph at different steps. This is helpful for memory, debugging, and continuing conversations. For a small command-line project, checkpointing can start simple, but it is useful to understand because real agent applications often need persistent state.

LangGraph can work with LangChain models, prompts, retrievers, and tools. This makes it natural to combine with vector stores such as Chroma and model providers such as OpenAI. The graph controls the workflow, while the retriever and model do specialized jobs inside individual nodes.

In this project, LangGraph will control the assistant. The graph will decide whether to retrieve notes, retrieve matching chunks, check whether the chunks are useful, possibly rewrite the question, and finally generate a grounded answer with sources.
