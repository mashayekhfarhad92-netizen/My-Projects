# RAG Basics

Retrieval-Augmented Generation, usually called RAG, is a pattern for building applications that answer questions using external knowledge. A normal language model answers from what it already learned during training. That can be useful, but it has limits. The model may not know private documents, recent updates, or the exact wording of your own course notes. RAG solves this by retrieving relevant text first, then asking the model to answer using that retrieved context.

A simple RAG pipeline usually has two main phases: indexing and answering. During indexing, documents are loaded, split into smaller chunks, converted into embeddings, and stored in a vector database. During answering, the user asks a question, the system embeds the question, searches for similar chunks, and sends those chunks to the language model as context.

The most important idea in RAG is grounding. A grounded answer is based on the retrieved documents rather than only on the model's memory. Good RAG systems also show sources, so the user can check where the answer came from. This is especially important when the assistant is used for studying, research, or internal company documentation.

RAG is not magic. If the retriever finds weak or unrelated chunks, the final answer may also be weak. This problem is sometimes called garbage in, garbage out. The generation step depends heavily on retrieval quality. That is why chunking strategy, metadata, embeddings, and search configuration matter.

There are several common failure cases. The system may retrieve irrelevant documents, miss the best document, retrieve too much context, or answer even when the context is not enough. A simple RAG pipeline often retrieves first and answers second every time, even when retrieval is unnecessary or when the retrieved information is poor.

Agentic RAG improves this by adding decision-making. Instead of always following one fixed path, the system can decide whether retrieval is needed, grade the retrieved documents, rewrite the question, retrieve again, or refuse to answer if the sources are not strong enough. This makes the workflow more flexible and often more reliable.

In this project, RAG will be used to answer questions from course notes. The assistant should not only return a fluent answer. It should also explain the answer using the notes and list the source files that supported the response.
