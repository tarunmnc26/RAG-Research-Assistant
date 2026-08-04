from pathlib import Path
import fitz

from src.config import DATA_DIR


def load_pdf(pdf_path: Path):
    """
    Extract text from a single PDF.

    Returns:
        List[dict]
    """

    doc = fitz.open(pdf_path)

    pages = []

    for page_number in range(len(doc)):

        page = doc.load_page(page_number)

        pages.append(
            {
                "document": pdf_path.name,
                "page": page_number + 1,
                "text": page.get_text(),
            }
        )

    doc.close()

    return pages


def load_all_pdfs():

    all_pages = []

    pdf_files = sorted(DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found inside {DATA_DIR}"
        )

    for pdf in pdf_files:

        print(f"Loading {pdf.name}...")

        pages = load_pdf(pdf)

        all_pages.extend(pages)

    return all_pages


def sample_document(
    text: str,
    sample_size: int = 4000,
):
    """
    Sample the beginning, middle, and end of a document.

    This provides better coverage of long documents while
    staying within the LLM context window.
    """

    if len(text) <= sample_size * 3:
        return text

    beginning = text[:sample_size]

    middle_start = len(text) // 2 - sample_size // 2
    middle = text[
        middle_start: middle_start + sample_size
    ]

    end = text[-sample_size:]

    return (
        beginning
        + "\n\n"
        + middle
        + "\n\n"
        + end
    )