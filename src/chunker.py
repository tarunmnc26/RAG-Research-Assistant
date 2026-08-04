from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import CHUNK_SIZE, CHUNK_OVERLAP

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
)


def chunk_pages(pages):

    all_chunks = []

    chunk_id = 0

    for page in pages:
        
        chunk_index=0;

        chunks = text_splitter.split_text(page["text"])

        for chunk in chunks:

            metadata={
                "chunk_id": chunk_id,
                "document": page["document"],
                "page": page["page"],
                "chunk_index": chunk_index,
                "token_count": len(chunk.split()),
                "text": chunk
            }

            chunk_id += 1
            chunk_index += 1
            all_chunks.append(metadata)
            
    return all_chunks