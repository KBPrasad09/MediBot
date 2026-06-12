"""
Component 4: SQL RAG — a plain Python function with three explicit steps:
  1. LLM translates the natural-language question into SQL
  2. Clean the raw LLM output to extract only the SQL statement
  3. Execute the SQL, then LLM turns the result into a natural-language answer

Only available to billing_executive and admin (enforced in main.py routing).
"""

import re
import sqlite3

from config import DB_PATH
from llm import chat

# Schema given to the LLM (inspected from mediassist.db beforehand)
DB_SCHEMA = """
Table: claims
  claim_id TEXT PRIMARY KEY, patient_id TEXT, patient_name TEXT,
  department TEXT (e.g. nephrology, cardiology, neurology),
  claim_type TEXT ('reimbursement' | 'cashless'),
  diagnosis_code TEXT (ICD-10), insurer TEXT,
  claimed_amount REAL, approved_amount REAL (NULL until approved),
  status TEXT ('pending' | 'approved' | 'rejected' | 'escalated' | 'submitted'),
  submitted_date TEXT (YYYY-MM-DD), resolved_date TEXT (NULL if unresolved)

Table: maintenance_tickets
  ticket_id TEXT PRIMARY KEY, equipment_name TEXT, equipment_id TEXT,
  category TEXT (e.g. sterilisation, infusion), campus TEXT,
  issue_type TEXT (e.g. preventive_maintenance, sensor_failure),
  fault_code TEXT, raised_by TEXT,
  raised_date TEXT (YYYY-MM-DD), resolved_date TEXT (NULL if open),
  status TEXT ('open' | 'in_progress' | 'resolved' | 'escalated'), resolution_note TEXT
"""

SQL_SYSTEM = f"""You translate questions into a single SQLite SELECT query.
Database schema:
{DB_SCHEMA}
Rules: return ONLY the SQL statement. No explanation, no markdown fences.
Only SELECT statements — never INSERT/UPDATE/DELETE/DROP."""

ANSWER_SYSTEM = """You are MediBot. Given a user's question, the SQL that was run,
and the raw query result, answer the question in clear natural language.
Mention concrete numbers. If the result is empty, say no matching records exist."""


def clean_sql(raw: str) -> str:
    """Step 2: extract just the SQL statement from raw LLM output."""
    # Strip markdown fences like ```sql ... ```
    fence = re.search(r"```(?:sql)?\s*(.*?)```", raw, re.DOTALL | re.IGNORECASE)
    sql = fence.group(1) if fence else raw
    # Keep from the first SELECT onward (drops any leading prose)
    match = re.search(r"(SELECT\b.*)", sql, re.DOTALL | re.IGNORECASE)
    if not match:
        raise ValueError(f"No SELECT statement found in LLM output: {raw!r}")
    sql = match.group(1).strip().rstrip(";")
    # Safety: refuse anything that isn't a read
    if re.search(r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE)\b", sql, re.IGNORECASE):
        raise ValueError("Only SELECT queries are allowed.")
    return sql


def sql_rag_chain(question: str) -> str:
    """Plain Python function: NL question -> SQL -> execute -> NL answer."""
    # Step 1: question -> SQL
    raw_sql = chat(SQL_SYSTEM, question)

    # Step 2: clean
    sql = clean_sql(raw_sql)
    print(f"  sql_rag: {sql}")

    # Step 3: execute, then result -> natural language
    con = sqlite3.connect(DB_PATH)
    try:
        cur = con.execute(sql)
        columns = [d[0] for d in cur.description]
        rows = cur.fetchmany(50)
    finally:
        con.close()

    result_text = f"Columns: {columns}\nRows: {rows}"
    return chat(
        ANSWER_SYSTEM,
        f"Question: {question}\n\nSQL executed: {sql}\n\nResult:\n{result_text}",
    )


if __name__ == "__main__":
    # The 4 analytical demo questions (evaluation criterion)
    for q in [
        "How many billing claims are currently pending?",
        "What is the total approved amount for cardiology claims?",
        "Which insurer has the most rejected claims?",
        "How many maintenance tickets for infusion equipment are still open or in progress?",
    ]:
        print(f"\nQ: {q}")
        print(f"A: {sql_rag_chain(q)}")
