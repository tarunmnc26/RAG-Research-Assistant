import json
from pathlib import Path

from pydantic import BaseModel

from src.config import DATA_DIR, LLM_MODEL, client
from src.pdf_loader import load_pdf,sample_document
from src.prompt_builder import build_dataset_prompt


class DatasetQuestion(BaseModel):
    question: str
    difficulty: str
    category: str


class DatasetResponse(BaseModel):
    questions: list[DatasetQuestion]


def generate_questions(
    document_name: str,
    text: str,
):

    print(f"Generating questions for {document_name}...")

    prompt = build_dataset_prompt(
        document_name,
        text,
    )

    try:

        response = client.models.generate_content(
            model=LLM_MODEL,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_schema": DatasetResponse,
            },
        )

        return [
            question.model_dump()
            for question in response.parsed.questions
        ]

    except Exception as e:

        print(
            f"Failed to generate questions for {document_name}: {e}"
        )

        return []


if __name__ == "__main__":

    dataset = []

    question_id = 1

    pdf_files = sorted(DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found inside {DATA_DIR}"
        )

    for pdf_path in pdf_files:

        pages = load_pdf(pdf_path)

        text = "\n".join(
            page["text"]
            for page in pages
        )
        
        sample_text=sample_document(text)

        questions = generate_questions(
            pdf_path.name,
            sample_text,
        )

        for question in questions:

            question["id"] = question_id
            question["document"] = pdf_path.name

            dataset.append(question)

            question_id += 1

    output_path = Path(__file__).parent / "dataset.json"

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            dataset,
            f,
            indent=4,
        )

    print("\n" + "=" * 50)
    print(f"Generated {len(dataset)} evaluation questions.")
    print(f"Saved to: {output_path}")
    print("=" * 50)