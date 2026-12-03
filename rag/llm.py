"""Grounded answer generation with Groq."""
from __future__ import annotations

import os

from groq import Groq

SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered context passages provided. "
    "Cite the passages you use inline like [1] or [2][3]. "
    "If the passages do not contain enough information, reply exactly: "
    "\"I don't have enough information in the uploaded documents to answer that.\" "
    "Never use outside knowledge."
)


def build_context(hits: list[dict]) -> str:
    return "\n\n".join(
        f"[{i}] ({h['source']}, page {h['page']})\n{h['text']}" for i, h in enumerate(hits, 1)
    )


def generate_answer(question: str, hits: list[dict], api_key: str | None = None,
                    model: str | None = None) -> str:
    api_key = api_key or os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set.")
    client = Groq(api_key=api_key)
    resp = client.chat.completions.create(
        model=model or os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{build_context(hits)}\n\nQuestion: {question}"},
        ],
    )
    return resp.choices[0].message.content.strip()
