# Vector Stores

A vector store is a database designed to search by meaning instead of only by exact keywords. In a RAG system, documents are converted into embeddings. An embedding is a list of numbers that represents the semantic meaning of a piece of text. Texts with similar meanings usually have embeddings that are close to each other in vector space.

For example, the question "How does agentic RAG improve retrieval?" may be close to a note chunk that says "Agentic RAG can grade retrieved documents and rewrite weak questions." The words are not exactly the same, but the meaning is related. A vector store makes it possible to find this kind of match.

The normal indexing flow is: load documents, split them into chunks, create embeddings for each chunk, and store those embeddings with the original text and metadata. Metadata is extra information attached to each chunk. In this project, useful metadata includes the source file path, document title, and maybe chunk number.

During question answering, the system creates an embedding for the user's question and asks the vector store for the most similar chunks. The vector store returns documents with their page content and metadata. These documents are then passed into the language model as context.

Chroma is a common local vector store for small projects. It can persist data to disk, which means the index can be reused without rebuilding it every time. This is useful for a course-notes assistant because the notes may not change every time the program runs.

The number of retrieved chunks matters. If the system retrieves too few chunks, it may miss important information. If it retrieves too many, the model may receive noisy context. A common starting point is to retrieve three to five chunks, then adjust based on answer quality.

Vector search is powerful, but it is not perfect. It can return chunks that sound related but do not actually answer the question. This is why agentic RAG often includes a retrieval grading step. The graph can ask a model whether each retrieved chunk is relevant to the question. If the context is weak, the graph can rewrite the question and retrieve again.

In this project, the vector store will hold embeddings for Markdown course notes. It will support the retrieval node in the LangGraph workflow and provide source metadata for the final answer.
