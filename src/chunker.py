from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150,
)


def chunk_pages(pages):

    all_chunks = []

    chunk_id = 0

    for page in pages:

        chunks = text_splitter.split_text(page["text"])

        for chunk in chunks:

            all_chunks.append(
                {
                    "chunk_id": chunk_id,
                    "source": page["source"],
                    "page": page["page"],
                    "text": chunk,
                }
            )

            chunk_id += 1

    return all_chunks