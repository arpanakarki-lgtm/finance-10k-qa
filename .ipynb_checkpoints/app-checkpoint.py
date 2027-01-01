import json
import re
import faiss
import numpy as np
import streamlit as st
from google import genai
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="Apple 10-K Q&A", layout="wide")
st.title("Grounded Financial Filing Q&A")
st.caption("Hybrid retrieval (BM25 + FAISS) with page citations and refusal guard.")

SYSTEM_PROMPT = """Answer ONLY from the evidence blocks below.
- Cite page numbers like [p.21].
- If the evidence does not support the answer, reply: "Not enough evidence in the filing."
- Never invent numbers, dates, or forecasts."""


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


@st.cache_resource
def load_retriever(chunks_path: str = "chunks.json"):
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = embedder.encode(
        [c["text"] for c in chunks],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    embeddings = np.asarray(embeddings, dtype="float32")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return chunks, bm25, embedder, index


def retrieve_hybrid(query, chunks, bm25, embedder, index, top_k=4, candidate_k=15, rrf_k=60):
    bm25_scores = bm25.get_scores(tokenize(query))
    bm25_order = [
        idx for idx, _ in sorted(enumerate(bm25_scores), key=lambda x: x[1], reverse=True)[:candidate_k]
    ]

    q_emb = embedder.encode([query], normalize_embeddings=True)
    _, vec_ids = index.search(np.asarray(q_emb, dtype="float32"), candidate_k)
    vec_order = [int(i) for i in vec_ids[0] if i != -1]

    rrf_scores = {}
    for rank, idx in enumerate(bm25_order, start=1):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)
    for rank, idx in enumerate(vec_order, start=1):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)

    ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    top_score = ranked[0][1] if ranked else 0.0
    results = [(chunks[idx], score) for idx, score in ranked]
    return results, top_score


chunks, bm25, embedder, index = load_retriever()

query = st.text_input(
    "Ask a question about report.pdf",
    placeholder="What foreign exchange and margin risks are mentioned?",
)

if query:
    results, top_score = retrieve_hybrid(query, chunks, bm25, embedder, index)

    if top_score < 0.01:
        st.warning("Not enough evidence in the filing.")
    else:
        evidence = "\n\n---\n\n".join(
            f"[p.{c['page']} | {c['id']}]\n{c['text']}" for c, _ in results
        )
        api_key = st.secrets.get("GEMINI_API_KEY", "")
        if not api_key:
            st.error("Add GEMINI_API_KEY to .streamlit/secrets.toml or Streamlit Cloud Secrets.")
        else:
            client = genai.Client(api_key=api_key)
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=f"{SYSTEM_PROMPT}\n\nEVIDENCE:\n{evidence}\n\nQUESTION: {query}",
            )
            st.markdown("### Answer")
            st.write(response.text)

        st.markdown("### Retrieved Evidence")
        for c, score in results:
            with st.expander(f"Page {c['page']} · {c['id']} · RRF {score:.4f}"):
                st.write(c["text"])