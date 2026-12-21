# Team notes: vector search (sample internal doc)

Replace or add your own .md / .txt files in this folder. Scout's "docs" tool searches them paragraph by paragraph.

Our DocuMind service stores document chunks in PostgreSQL with the pgvector extension. Embeddings come from Gemini's gemini-embedding-001 model at 768 dimensions.

Retrieval fetches the 20 nearest chunks by cosine distance, then re-ranks them with Maximal Marginal Relevance (lambda 0.7) and sends the top 5 to the model, so the answer sees relevant but non-duplicate passages.

We have not added an HNSW index yet. With fewer than about 100k chunks a sequential scan is fast enough; past that, an HNSW index on the embedding column is the planned next step.
