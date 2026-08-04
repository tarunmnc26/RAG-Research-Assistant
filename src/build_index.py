from src.pdf_loader import load_all_pdfs

from src.chunker import chunk_pages
from src.embedding import generate_embeddings
from src.faiss_index import build_faiss_index

from src.utils import (
    save_embeddings,
    save_index,
    save_metadata,
)


if __name__ == "__main__":

    pages = load_all_pdfs()

    chunks = chunk_pages(pages)

    embeddings = generate_embeddings(chunks)

    index = build_faiss_index(embeddings)

    save_index(index)

    save_metadata(chunks)

    save_embeddings(embeddings)

    print("Index built successfully!")