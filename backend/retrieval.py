"""
Components 2 + 3: Hybrid RAG (dense + BM25, single fused Qdrant query)
with cross-encoder reranking. RBAC is enforced INSIDE the vector store
query via an access_roles metadata filter — restricted chunks never
reach the reranker or the LLM.
"""

from fastembed import TextEmbedding, SparseTextEmbedding
from qdrant_client import QdrantClient, models
from sentence_transformers import CrossEncoder

from config import (
    QDRANT_PATH, COLLECTION_NAME,
    EMBED_MODEL, SPARSE_MODEL, RERANK_MODEL,
    CANDIDATES_K, RERANK_TOP_K,
)
from llm import chat

# Loaded once at import time
_client = QdrantClient(path=QDRANT_PATH)
_dense = TextEmbedding(EMBED_MODEL)
_sparse = SparseTextEmbedding(SPARSE_MODEL)
_reranker = CrossEncoder(RERANK_MODEL)


def _rbac_filter(role: str) -> models.Filter:
    """Metadata filter applied at the vector store query level (RBAC)."""
    return models.Filter(
        must=[models.FieldCondition(
            key="access_roles",
            match=models.MatchValue(value=role),
        )]
    )


def hybrid_search(question: str, role: str, limit: int = CANDIDATES_K) -> list[dict]:
    """
    Component 2: ONE Qdrant query that runs dense + BM25 prefetches and
    fuses the two ranked lists with Reciprocal Rank Fusion (RRF) server-side.
    Not two separate queries merged in application code.
    """
    dense_vec = next(_dense.embed([question])).tolist()
    sparse_emb = next(_sparse.embed([question]))
    sparse_vec = models.SparseVector(
        indices=sparse_emb.indices.tolist(),
        values=sparse_emb.values.tolist(),
    )
    rbac = _rbac_filter(role)

    result = _client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            models.Prefetch(query=dense_vec, using="dense", filter=rbac, limit=limit * 2),
            models.Prefetch(query=sparse_vec, using="bm25", filter=rbac, limit=limit * 2),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),  # server-side fusion
        query_filter=rbac,
        limit=limit,
        with_payload=True,
    )
    return [p.payload for p in result.points]


def rerank(question: str, candidates: list[dict], top_k: int = RERANK_TOP_K) -> list[dict]:
    """
    Component 3: cross-encoder scores (question, chunk) PAIRS jointly,
    then narrows the broad candidate set to the top_k passed to the LLM.
    """
    if not candidates:
        return []
    pairs = [(question, c["text"]) for c in candidates]
    scores = _reranker.predict(pairs)
    # keep each candidate's original hybrid-retrieval position (1-based)
    ranked = sorted(
        zip(scores, range(1, len(candidates) + 1), candidates),
        key=lambda x: x[0], reverse=True,
    )
    print(f"\n  Reranking: '{question[:60]}'")
    print(f"  {'new':>4} {'hybrid':>7} {'score':>8}  document | section")
    for new_pos, (score, hybrid_pos, cand) in enumerate(ranked, start=1):
        marker = " <-- kept" if new_pos <= top_k else ""
        print(f"  {new_pos:>4} {hybrid_pos:>7} {score:>8.3f}  "
              f"{cand['source_document']} | {cand['section_title'][:40]}{marker}")
    return [c for _, _, c in ranked[:top_k]]


ANSWER_SYSTEM = """You are MediBot, the internal assistant of MediAssist Health Network.
Answer ONLY from the provided context. If the context does not contain the
answer, say you don't have that information in the documents you can access.
Be concise and clinically precise. Do not invent dosages, codes, or policies."""


def hybrid_rag_chain(question: str, role: str) -> dict:
    """Full pipeline: hybrid retrieval (RBAC-filtered) -> rerank -> LLM answer."""
    candidates = hybrid_search(question, role)          # broad set (top-10)
    top_chunks = rerank(question, candidates)           # narrowed (top-3)

    if not top_chunks:
        return {
            "answer": (
                f"As a {role}, you do not have access to documents that answer this. "
                f"I can only answer from your permitted collections."
            ),
            "sources": [],
        }

    context = "\n\n---\n\n".join(
        f"[{c['source_document']} | {c['section_title']}]\n{c['text']}"
        for c in top_chunks
    )
    answer = chat(ANSWER_SYSTEM, f"Context:\n{context}\n\nQuestion: {question}")

    return {
        "answer": answer,
        "sources": [
            {
                "source_document": c["source_document"],
                "section_title": c["section_title"],
                "collection": c["collection"],
            }
            for c in top_chunks
        ],
    }


def dense_only_search(question: str, role: str, limit: int = CANDIDATES_K) -> list[dict]:
    """Baseline retriever (no BM25) — used only to demonstrate that hybrid
    retrieval is better, per the evaluation criteria."""
    dense_vec = next(_dense.embed([question])).tolist()
    result = _client.query_points(
        collection_name=COLLECTION_NAME,
        query=dense_vec,
        using="dense",
        query_filter=_rbac_filter(role),
        limit=limit,
        with_payload=True,
    )
    return [p.payload for p in result.points]


def compare_dense_vs_hybrid(question: str, role: str) -> None:
    """Side-by-side: dense-only vs hybrid top results for the same query."""
    dense_results = dense_only_search(question, role)
    hybrid_results = hybrid_search(question, role)
    print(f"\n=== '{question}'  (role: {role})")
    print(f"{'rank':>4}  {'DENSE-ONLY':<55} | HYBRID (dense+BM25 RRF)")
    for i in range(max(len(dense_results), len(hybrid_results))):
        d = dense_results[i] if i < len(dense_results) else None
        h = hybrid_results[i] if i < len(hybrid_results) else None
        d_label = f"{d['source_document']} | {d['section_title'][:25]}" if d else ""
        h_label = f"{h['source_document']} | {h['section_title'][:25]}" if h else ""
        print(f"{i + 1:>4}  {d_label:<55} | {h_label}")


if __name__ == "__main__":
    # Run from backend/ (with the FastAPI server stopped):
    #   python retrieval.py
    #
    # Part 1 — dense-only vs hybrid (evaluation criterion: hybrid demonstrably
    # better). Exact-term queries (drug names, model numbers, codes) are where
    # BM25 keyword matching beats pure semantic search.
    COMPARE_QUERIES = [
        ("technician", "SterilPro 3000 calibration schedule"),
        ("doctor", "ICD code N17.9 treatment protocol"),
        ("nurse", "correct IV cannula size for a paediatric patient under 5kg"),
    ]
    for role, q in COMPARE_QUERIES:
        compare_dense_vs_hybrid(q, role)

    # Part 2 — reranking validation (assignment tip): watch the 'hybrid'
    # column; chunks ranked 4th-10th often land in the top 3 after scoring.
    RERANK_QUERIES = [
        ("doctor", "What is the recommended dosage adjustment for renal impairment?"),
        ("billing_executive", "documents required for cashless claim submission"),
    ]
    for role, q in RERANK_QUERIES:
        candidates = hybrid_search(q, role)
        rerank(q, candidates)
