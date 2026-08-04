from pathlib import Path
import fitz

from chunker import chunk_pages
from embedding import generate_embeddings
from faiss_index import build_faiss_index
from utils import save_embeddings, save_index, save_metadata
# ----------------------------
# Paths
# ----------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FOLDER = BASE_DIR / "data"


# ----------------------------
# Load a single PDF
# ----------------------------

def load_pdf(pdf_path: Path):
    """
    Extracts text from every page of a PDF.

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


# ----------------------------
# Load all PDFs
# ----------------------------

def load_all_pdfs():
    all_pages = []

    pdf_files = sorted(DATA_FOLDER.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found inside {DATA_FOLDER}"
        )

    for pdf in pdf_files:
        print(f"Loading {pdf.name}...")

        pages = load_pdf(pdf)

        all_pages.extend(pages)

    return all_pages


# ----------------------------
# Main
# ----------------------------


if __name__ == "__main__":

    pages = load_all_pdfs()

    chunks = chunk_pages(pages)

    embeddings = generate_embeddings(chunks)
    
    save_embeddings(embeddings)

    index = build_faiss_index(embeddings)

    save_index(index)

    save_metadata(chunks)

    print("Index built successfully!")