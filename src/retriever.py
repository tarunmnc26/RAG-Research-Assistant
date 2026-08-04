import numpy as np

from embedding import model
from utils import load_index, load_metadata, load_embeddings

index = load_index()
metadata = load_metadata()
embeddings = load_embeddings()

# ----------------------------------------
# Metadata Lookup
# ----------------------------------------

metadata_lookup = {}

for chunk in metadata:
    key = (
        chunk["document"],
        chunk["page"],
        chunk["chunk_index"],
    )
    metadata_lookup[key] = chunk


# ----------------------------------------
# Query Embedding
# ----------------------------------------

def embed_query(question):

    embedding = model.encode(
        question,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    return np.array(
        [embedding],
        dtype=np.float32,
    )


# ----------------------------------------
# Retrieve Top-k Chunks
# ----------------------------------------

def retrieve(question, k=15):

    query_vector = embed_query(question)

    distances, indices = index.search(
        query_vector,
        k,
    )

    results = []

    for score, idx in zip(distances[0], indices[0]):

        if idx == -1:
            continue

        chunk = metadata[idx].copy()

        chunk["score"] = float(score)

        results.append(chunk)

    return results


# ----------------------------------------
# Parent / Neighbor Context Expansion
# ----------------------------------------

def expand_context(results, window=1):

    expanded = []

    seen = set()

    for chunk in results:

        document = chunk["document"]
        page = chunk["page"]
        chunk_index = chunk["chunk_index"]

        for offset in range(-window, window + 1):

            key = (
                document,
                page,
                chunk_index + offset,
            )

            neighbour = metadata_lookup.get(key)

            if neighbour is None:
                continue

            if neighbour["chunk_id"] in seen:
                continue

            expanded.append(neighbour)

            seen.add(neighbour["chunk_id"])

    expanded.sort(
        key=lambda x: (
            x["document"],
            x["page"],
            x["chunk_index"],
        )
    )

    return expanded


# if __name__ == "__main__":

#     question = input("Question: ")

#     results = retrieve(question)

#     print()

#     for i, chunk in enumerate(results, 1):

#         print(f"Result {i}")
#         print(f"Source : {chunk['source']}")
#         print(f"Page   : {chunk['page']}")
#         print(chunk["text"])
#         print("-" * 80)