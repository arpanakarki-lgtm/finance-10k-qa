Financial Document Q&A Assistant (RAG)

A citation-grounded Q&A web app built with Streamlit,FAISS,BM25 and the Gemini API (gemini-3.5-flash-lite) to query Apple's FY2026 Form 10-K (123 pages, 814 chunks)

*Key Features
- Hybrid Retrieval: Combines keyword matching (rank-bm25) and semantic vector search (all-MiniLM-L6-v2 + faiss-cpu) using Reciprocal Rank Fusion (RRF).
- Grounded Citations: Returns answers with [p.XX] page citations and expandable source evidence cards.
- Refusal Guard: Refuses to answer when retrieval evidence is too weak to prevent hallucinations.

*Tech Stack
Python, Streamlit, Google GenAI, FAISS, BM25, Sentence-Transformers, NumPy
