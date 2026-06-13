# Chunking

Chunking is the process of splitting large documents into smaller pieces before storing them in a vector database. It is one of the most important design choices in a RAG system. A language model usually cannot receive an entire knowledge base as context, so the system must retrieve only the most relevant parts. Good chunks make that retrieval easier.

A chunk should be large enough to contain useful meaning, but small enough to stay focused. If chunks are too small, they may lose context. For example, a chunk that only says "This improves reliability" is not useful because the reader does not know what "this" means. If chunks are too large, they may contain several unrelated ideas, which can confuse retrieval and generation.

Many RAG systems use character-based or token-based splitting. A simple starting point is to use chunks of around 500 to 1,000 characters with some overlap. Overlap means that the end of one chunk is repeated at the beginning of the next chunk. This helps preserve context across boundaries.

Markdown files can also be split by structure. Headings, sections, and paragraphs often represent meaningful units. For course notes, a heading-based splitter can be useful because each section usually covers one concept. However, some sections may still be too long, so a second splitting step may be needed.

Chunk metadata is also important. Each chunk should remember where it came from. At minimum, this project should store the source filename. Later, it could also store the heading, chunk number, or page number. Source metadata allows the assistant to show citations such as `notes/rag_basics.md`.

Chunking affects answer quality directly. If the best information is split badly, retrieval may fail. If chunks include too much unrelated text, the model may answer from the wrong part of the context. Testing questions against the notes is the best way to improve chunking.

In this project, the first version can use a simple text splitter with overlap. After the basic system works, the chunking strategy can be improved by respecting Markdown headings. The goal is not to make perfect chunks immediately. The goal is to create chunks that are clear, searchable, and useful for grounded answers.
