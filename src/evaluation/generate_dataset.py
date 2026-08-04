import json
from pathlib import Path
import time
from pydantic import BaseModel

from src.config import (
    DATA_DIR,
    LLM_MODEL,
    client,
    MIN_PAGE_WORDS,
    REQUEST_INTERVAL,
    MAX_RETRIES,
    RETRY_DELAY,
)

from src.pdf_loader import load_pdf
from src.prompt_builder import build_dataset_prompt


class DatasetQuestion(BaseModel):
    question: str
    difficulty: str
    category: str


class DatasetResponse(BaseModel):
    questions: list[DatasetQuestion]


def select_pages(pages):
    """
    Select representative pages from a paper.

    Strategy:
    - Skip short pages.
    - Skip references/acknowledgements.
    - Sample pages from 25%, 50%, and 75% of the paper.
    """

    valid_pages = []

    for page in pages:

        text = page["text"].strip()
        text_lower = text.lower()

        if len(text.split()) < MIN_PAGE_WORDS:
            continue

        if (
            "references" in text_lower
            or "bibliography" in text_lower
            or "acknowledgement" in text_lower
            or "acknowledgments" in text_lower
        ):
            continue

        valid_pages.append(page)

    if len(valid_pages) <= 3:
        return valid_pages

    n = len(valid_pages)

    selected = []
    seen = set()

    for idx in [
        n // 4,
        n // 2,
        (3 * n) // 4,
    ]:

        page = valid_pages[idx]

        if page["page"] not in seen:
            selected.append(page)
            seen.add(page["page"])

    return selected


def generate_questions(
    document_name: str,
    page_number: int,
    text: str,
):

    print(
        f"Generating question for "
        f"{document_name} (Page {page_number})..."
    )

    prompt = build_dataset_prompt(
        document_name=document_name,
        page_number=page_number,
        text=text,
    )

    for attempt in range(MAX_RETRIES):

        start = time.perf_counter()

        try:

            response = client.models.generate_content(
                model=LLM_MODEL,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": DatasetResponse,
                },
            )

            parsed = response.parsed

            if parsed is None:
                return []

            elapsed = time.perf_counter() - start

            sleep_time = max(
                0,
                REQUEST_INTERVAL - elapsed,
            )

            time.sleep(sleep_time)

            return [
                question.model_dump()
                for question in parsed.questions
            ]

        except Exception as e:

            print(e)

            if attempt == MAX_RETRIES - 1:

                print(
                    f"Failed to generate question for "
                    f"{document_name} (Page {page_number})"
                )

                return []

            print(
                f"Retrying in {RETRY_DELAY} seconds..."
            )

            time.sleep(RETRY_DELAY)


if __name__ == "__main__":

    dataset = []

    question_id = 1

    pdf_files = sorted(DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found inside {DATA_DIR}"
        )

    print(f"Found {len(pdf_files)} PDF(s).\n")

    for pdf_path in pdf_files:

        print("=" * 60)
        print(f"Processing {pdf_path.name}")
        print("=" * 60)

        pages = load_pdf(pdf_path)

        selected_pages = select_pages(pages)

        for page in selected_pages:

            questions = generate_questions(
                document_name=pdf_path.name,
                page_number=page["page"],
                text=page["text"],
            )

            for question in questions:

                question["id"] = question_id
                question["document"] = pdf_path.name
                question["page"] = page["page"]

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
            ensure_ascii=False,
        )

    print("\n" + "=" * 60)
    print("Dataset generation complete!")
    print(f"Questions Generated : {len(dataset)}")
    print(f"Output File         : {output_path}")
    print("=" * 60)