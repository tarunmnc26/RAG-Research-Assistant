from pydantic import BaseModel

from src.config import client, LLM_MODEL
from src.prompt_builder import build_verification_prompt


class VerificationResult(BaseModel):
    verified: bool
    reason: str


def verify_answer(question, context, answer):

    prompt = build_verification_prompt(
        question,
        context,
        answer,
    )

    response = client.models.generate_content(
        model=LLM_MODEL,
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": VerificationResult,
        },
    )

    return response.parsed

