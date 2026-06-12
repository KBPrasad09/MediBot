"""Thin wrapper around the Groq cloud inference API."""

import os
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

from config import GROQ_MODEL

# Loads GROQ_API_KEY from MediBot/.env (falls back to real env vars)
load_dotenv(Path(__file__).parent.parent / ".env")

_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))


def chat(system: str, user: str, temperature: float = 0.1) -> str:
    """Single-turn completion against the cloud-hosted LLM."""
    response = _client.chat.completions.create(
        model=GROQ_MODEL,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return response.choices[0].message.content.strip()
