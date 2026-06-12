"""Shared configuration for MediBot backend."""

from pathlib import Path

BASE_DIR = Path(__file__).parent.parent          # MediBot/
DATA_DIR = BASE_DIR / "mediassist_data"
DB_PATH = DATA_DIR / "db" / "mediassist.db"
QDRANT_PATH = str(BASE_DIR / "qdrant_db")        # embedded local Qdrant
COLLECTION_NAME = "medibot_hybrid"

# Models
GROQ_MODEL = "openai/gpt-oss-20b"                # cloud LLM (set GROQ_API_KEY env var)
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SPARSE_MODEL = "Qdrant/bm25"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Retrieval sizes: broad candidate set -> reranker narrows it down
CANDIDATES_K = 10
RERANK_TOP_K = 3

# RBAC access matrix (assignment spec)
ACCESS_MATRIX = {
    "doctor":            ["general", "clinical", "nursing"],
    "nurse":             ["general", "nursing"],
    "billing_executive": ["general", "billing"],
    "technician":        ["general", "equipment"],
    "admin":             ["general", "clinical", "nursing", "billing", "equipment"],
}

SQL_RAG_ROLES = {"billing_executive", "admin"}

# Demo accounts (assignment spec)
DEMO_USERS = {
    "dr.mehta":     {"password": "doctor",            "role": "doctor"},
    "nurse.priya":  {"password": "nurse",             "role": "nurse"},
    "billing.ravi": {"password": "billing_executive", "role": "billing_executive"},
    "tech.anand":   {"password": "technician",        "role": "technician"},
    "admin.sys":    {"password": "admin",             "role": "admin"},
}
