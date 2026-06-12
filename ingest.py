"""
Component 1: Document Ingestion with Docling & HybridChunker
------------------------------------------------------------
- Parses all PDFs + Markdown in mediassist_data/ with structural awareness
- Hierarchical chunking (HybridChunker): structure first, token limit second
- Each chunk's embedded text carries its parent section heading (contextualize)
- Full metadata schema: source_document, collection, access_roles,
  section_title, chunk_type
- Indexes dense (MiniLM) + sparse (BM25) vectors into ONE Qdrant collection
  so Component 2 can run a single fused hybrid query with an RBAC filter

Install:
    pip install docling qdrant-client fastembed transformers

Run once before starting the API:
    python ingest.py
"""

from pathlib import Path

from docling.document_converter import DocumentConverter
from docling.chunking import HybridChunker
from transformers import AutoTokenizer
from qdrant_client import QdrantClient, models
from fastembed import TextEmbedding, SparseTextEmbedding

# ---------------------------------------------------------------- config
DATA_DIR = Path(__file__).parent / "mediassist_data"
QDRANT_PATH = str(Path(__file__).parent / "qdrant_db")  # embedded local mode
COLLECTION_NAME = "medibot_hybrid"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # 384-dim dense
SPARSE_MODEL = "Qdrant/bm25"                             # sparse BM25
MAX_TOKENS = 256
BATCH_SIZE = 32

# Access matrix from the assignment (folder name == collection name)
ACCESS_ROLES = {
    "general":   ["doctor", "nurse", "billing_executive", "technician", "admin"],
    "clinical":  ["doctor", "admin"],
    "nursing":   ["nurse", "doctor", "admin"],
    "billing":   ["billing_executive", "admin"],
    "equipment": ["technician", "admin"],
}


# ---------------------------------------------------------------- helpers
def get_chunk_type(chunk) -> str:
    """Map docling item labels to the assignment's chunk_type values."""
    labels = {
        getattr(item.label, "value", str(item.label))
        for item in chunk.meta.doc_items
    }
    if "table" in labels:
        return "table"
    if "code" in labels:
        return "code"
    if labels == {"section_header"}:
        return "heading"
    return "text"


def build_chunks() -> list[dict]:
    """Parse every PDF/MD under DATA_DIR and return chunk records with metadata."""
    converter = DocumentConverter()
    tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)
    chunker = HybridChunker(tokenizer=tokenizer, max_tokens=MAX_TOKENS, merge_peers=True)

    records = []
    files = sorted(p for p in DATA_DIR.rglob("*") if p.suffix.lower() in {".pdf", ".md"})

    for file_path in files:
        collection = file_path.parent.name
        if collection not in ACCESS_ROLES:
            continue  # skips db/ folder etc.

        print(f"Parsing {collection}/{file_path.name} ...")
        doc = converter.convert(str(file_path)).document

        for chunk in chunker.chunk(doc):
            headings = chunk.meta.headings or []
            records.append({
                # contextualize() prefixes the chunk with its heading path,
                # so the EMBEDDED text carries section context (assignment req.)
                "text": chunker.contextualize(chunk),
                "source_document": file_path.name,
                "collection": collection,
                "access_roles": ACCESS_ROLES[collection],
                "section_title": headings[-1] if headings else "",
                "chunk_type": get_chunk_type(chunk),
            })

    print(f"\nTotal chunks: {len(records)}")
    return records


def index_chunks(records: list[dict]) -> QdrantClient:
    """Embed (dense + BM25 sparse) and upsert into a single Qdrant collection."""
    client = QdrantClient(path=QDRANT_PATH)
    dense_model = TextEmbedding(EMBED_MODEL)
    sparse_model = SparseTextEmbedding(SPARSE_MODEL)

    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            "dense": models.VectorParams(size=384, distance=models.Distance.COSINE),
        },
        sparse_vectors_config={
            "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF),
        },
    )
    # Fast keyword filtering on access_roles (RBAC filter field)
    client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name="access_roles",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )

    for start in range(0, len(records), BATCH_SIZE):
        batch = records[start:start + BATCH_SIZE]
        texts = [r["text"] for r in batch]
        dense_embs = list(dense_model.embed(texts))
        sparse_embs = list(sparse_model.embed(texts))

        points = [
            models.PointStruct(
                id=start + i,
                vector={
                    "dense": dense_embs[i].tolist(),
                    "bm25": models.SparseVector(
                        indices=sparse_embs[i].indices.tolist(),
                        values=sparse_embs[i].values.tolist(),
                    ),
                },
                payload=batch[i],
            )
            for i in range(len(batch))
        ]
        client.upsert(collection_name=COLLECTION_NAME, points=points)
        print(f"Indexed {start + len(batch)}/{len(records)}")

    return client


def verify_rbac(client: QdrantClient, role: str, query: str) -> None:
    """Sanity check: a filtered query must only return collections the role can see."""
    dense_model = TextEmbedding(EMBED_MODEL)
    query_vec = next(dense_model.embed([query])).tolist()

    result = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vec,
        using="dense",
        query_filter=models.Filter(
            must=[models.FieldCondition(
                key="access_roles",
                match=models.MatchValue(value=role),
            )]
        ),
        limit=3,
    )
    print(f"\n[{role}] '{query}'")
    for p in result.points:
        print(f"  {p.payload['collection']:>10} | {p.payload['source_document']}"
              f" | {p.payload['section_title'][:50]} | {p.payload['chunk_type']}")


if __name__ == "__main__":
    records = build_chunks()
    client = index_chunks(records)

    # RBAC smoke tests: nurse must never see billing/equipment results
    verify_rbac(client, role="nurse", query="insurance billing codes")
    verify_rbac(client, role="nurse", query="infection control hand hygiene")
    verify_rbac(client, role="billing_executive", query="claim submission procedure")
