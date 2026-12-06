# Architecture

```mermaid
flowchart TD
 A[Historical summaries] --> B[Clean and tokenize]
 B --> C[200-token chunks with 40-token overlap]
 C --> D[MiniLM normalized embeddings]
 D --> E[FAISS IndexFlatIP]
 Q[User question] --> F[Query embedding]
 F --> E
 E --> G[Top 2 and threshold 0.20]
 G --> H{Evidence available?}
 H -->|No| I[Abstain without API]
 H -->|Yes| J[Context and persona prompt]
 J --> K[Gemini]
 K --> L[Citation ID validation]
 L --> M[Answer and evidence]
```

The notebook creates the index. The app loads the saved index and metadata, checks their dimensions, and performs retrieval for each live question. The recorded demo is a separate replay mode, not a live evaluation. The persona prompts are retained from the notebook in `rag_engine.py`.
