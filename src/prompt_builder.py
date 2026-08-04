def build_answer_prompt(question: str, context: str):

    return f"""
You are a retrieval-augmented AI assistant.

Use ONLY the retrieved context below to answer the user's question.

If the context partially answers the question, provide the best possible answer using only that information.

If the context contains no relevant information, reply exactly:

"I don't know based on the provided documents."

Do NOT use outside knowledge.
Do NOT invent facts.
Keep the answer concise and factual.

Context:
{context}

Question:
{question}
"""


def build_verification_prompt(
    question: str,
    context: str,
    answer: str,
):

    return f"""
You are an AI verifier.

Your task is to determine whether the generated answer is fully supported by the retrieved context.

Rules:
- Use ONLY the retrieved context.
- Do NOT use outside knowledge.
- If every factual claim is supported, set verified=true.
- If any claim is unsupported or hallucinated, set verified=false.
- Give a short reason.

Question:
{question}

Retrieved Context:
{context}

Generated Answer:
{answer}
"""



def build_dataset_prompt(
    document_name: str,
    page_number: int,
    text: str,
):

    return f"""
You are generating an evaluation dataset for a Retrieval-Augmented Generation (RAG) system.

Document:
{document_name}

Page:
{page_number}

Content:
{text}

Generate EXACTLY ONE high-quality question.

Rules:

- The answer must be explicitly contained in THIS PAGE ONLY.
- Do NOT use information from other pages.
- Prefer conceptual or technical questions over trivial facts.
- Avoid questions that require outside knowledge.
- Avoid yes/no questions.

Return ONLY JSON.

Schema:

{{
    "questions": [
        {{
            "question": "...",
            "difficulty": "easy | medium | hard",
            "category": "definition | architecture | comparison | application"
        }}
    ]
}}
"""