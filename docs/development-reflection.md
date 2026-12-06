# Development reflection

This is an assessment prototype developed with ChatGPT assistance. The candidate configured Colab and API access, ran the notebook, inspected outputs, and iterated on retrieval and validation. The Streamlit wrapper was subsequently adapted from that notebook with AI assistance.

- Initial FAISS retrieval returned irrelevant documents even for recipe questions. A 0.20 similarity threshold was introduced, allowing API-free abstention.
- The first citation parser missed grouped IDs; the second recognizes them and permits citation-free abstention.
- Similarity is not proof of factual relevance. A question about ChatGPT in 2025 retrieved high-scoring historical passages unrelated to the actual event. Temporal instructions reduced speculation in the repeated test.
- Top-K 2 was selected to retain annotated recall while improving precision. Top-K 1 had higher aggregate F1 but lower recall.
- Baseline comparison was blocked by provider errors (429 quota, 503 demand, 404 model access). No baseline comparison scores were produced. Error logs are retained.
- Corpus coverage is limited: nine short English paraphrases and summaries, including a bibliographic description of a memoir and a secondary eulogy; not a full speech or memoir collection. Source references have not been independently audited for this release.
- No fine-tuning was performed. The English embedding model can be less effective for other languages. Citation validation only checks IDs, not entailment or historical accuracy. Some responses still contain extrapolations. No independent test-set or human expert evaluation was performed.
- Future work: expand a rights-cleared primary-source corpus, audit provenance, evaluate on held-out questions, add claim-level verification, improve multilingual retrieval, and complete baseline comparison when API access permits.
