"""
Component 5: FastAPI backend.

Routing logic (assignment spec):
    question + role
      -> analytical/numbers question?
           yes -> SQL RAG (billing_executive / admin only)
           no  -> Hybrid retrieval (RBAC filter at Qdrant level) -> rerank -> LLM

Run:  uvicorn main:app --reload --port 8000   (from the backend/ folder)
"""

import secrets

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from config import ACCESS_MATRIX, DEMO_USERS, SQL_RAG_ROLES
from llm import chat
from retrieval import hybrid_rag_chain
from sql_rag import sql_rag_chain

app = FastAPI(title="MediBot API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # Next.js dev server
    allow_methods=["*"],
    allow_headers=["*"],
)

# token -> role (in-memory session store; role is resolved SERVER-SIDE
# from the token so a client cannot claim a higher-privilege role)
SESSIONS: dict[str, dict] = {}


# ----------------------------------------------------------------- schemas
class LoginRequest(BaseModel):
    username: str
    password: str


class ChatRequest(BaseModel):
    question: str
    token: str


# ----------------------------------------------------------------- routing
ROUTER_SYSTEM = """Classify the user's question for an internal hospital assistant.
Reply with exactly one word:
- "sql" if it is an analytical/numbers question about billing claims or
  maintenance tickets (counts, totals, averages, statuses, dates in the database)
- "docs" if it should be answered from policy/clinical/procedure documents."""


def is_analytical(question: str) -> bool:
    try:
        return chat(ROUTER_SYSTEM, question).strip().lower().startswith("sql")
    except Exception:
        # Fallback heuristic if the router call fails
        keywords = ("how many", "count", "total", "average", "sum",
                    "claims", "tickets", "escalated", "approved amount")
        return any(k in question.lower() for k in keywords)


# ---------------------------------------------------------------- endpoints
@app.post("/login")
def login(body: LoginRequest):
    user = DEMO_USERS.get(body.username)
    if not user or user["password"] != body.password:
        raise HTTPException(status_code=401, detail="Invalid credentials")
    token = secrets.token_hex(16)
    SESSIONS[token] = {"username": body.username, "role": user["role"]}
    return {"token": token, "role": user["role"],
            "collections": ACCESS_MATRIX[user["role"]]}


@app.post("/chat")
def chat_endpoint(body: ChatRequest):
    session = SESSIONS.get(body.token)
    if not session:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    role = session["role"]  # server-side role — never trusted from the client

    if is_analytical(body.question):
        if role in SQL_RAG_ROLES:
            answer = sql_rag_chain(body.question)
            return {"answer": answer, "sources": [],
                    "retrieval_type": "sql_rag", "role": role}
        # Analytical question from a non-analytical role -> RBAC refusal
        return {
            "answer": (
                f"As a {role}, you do not have access to analytical database queries. "
                f"I can only answer questions from these collections: "
                f"{', '.join(ACCESS_MATRIX[role])}."
            ),
            "sources": [], "retrieval_type": "sql_rag", "role": role,
        }

    result = hybrid_rag_chain(body.question, role)
    return {**result, "retrieval_type": "hybrid_rag", "role": role}


@app.get("/collections/{role}")
def collections(role: str):
    if role not in ACCESS_MATRIX:
        raise HTTPException(status_code=404, detail="Unknown role")
    return {"role": role, "collections": ACCESS_MATRIX[role]}


@app.get("/health")
def health():
    return {"status": "ok"}
