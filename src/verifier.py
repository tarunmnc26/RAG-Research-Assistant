from pydantic import BaseModel
from config import client
from typing import cast

class VerificationResult(BaseModel):
    verified: bool
    reason: str


def verify_answer(question: str, context: str, answer: str) -> VerificationResult:

    prompt = f"""
You are an AI verifier.

Your task is to determine whether the generated answer is fully supported by the retrieved context.

Rules:
- Only use the retrieved context.
- Do NOT use outside knowledge.
- If every factual claim is supported, set verified=True.
- If any claim is unsupported or hallucinated, set verified=False.
- Give a short reason.

Question:
{question}

Retrieved Context:
{context}

Generated Answer:
{answer}
"""

    response = client.models.generate_content(
        model="gemini-3.1-flash-lite",
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": VerificationResult,
        },
    )

    parsed = response.parsed

    if parsed is None:
        raise ValueError("Failed to parse model response.")

    return cast(VerificationResult, parsed)

