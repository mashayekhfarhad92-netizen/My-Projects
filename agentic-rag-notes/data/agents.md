# Agents

An agent is an AI system that can make decisions about what actions to take. A simple language model call receives input and produces output. An agent has more control over the process. It may choose tools, inspect results, retry a step, or stop when it has enough information.

In the context of RAG, an agentic system does not always follow the same fixed path. A simple RAG application usually retrieves documents and then generates an answer. An agentic RAG application can decide whether retrieval is needed at all. For example, if the user says "hello", the assistant does not need to search the notes. If the user asks "What is chunking?", retrieval is useful.

Agents often use tools. A tool is a function the model can call to interact with something outside itself. In this project, the main tool-like capability is retrieval from the vector store. The graph can decide to use retrieval when the question requires course-note knowledge.

Agentic behavior can also include grading and rewriting. After retrieval, the system can check whether the retrieved chunks actually answer the question. If they do not, the system can rewrite the question into a clearer search query and try again. This is useful because users often ask vague or conversational questions.

A good agent needs boundaries. It should not endlessly retry. It should have a maximum number of retrieval or rewrite attempts. It should also know when to say that the notes do not contain enough information. This is better than inventing an answer that sounds confident but is not grounded.

LangGraph is useful for agents because it makes the decision process explicit. Each node handles one responsibility, and conditional edges decide the next step. This is easier to understand than hiding all behavior inside one large prompt.

In this project, the assistant will be agentic but still simple. It will not browse the web or use many external tools. Its job is focused: answer questions from course notes. The agentic part is the workflow around retrieval. It can decide, retrieve, grade, rewrite, and answer with sources. This small scope makes the project realistic while still teaching important agent design skills.
