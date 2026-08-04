import numpy as np

from src.embedding import model
from src.utils import load_index, load_metadata, load_embeddings
from src.mmr import maximal_marginal_relevance
from src.config import RETRIEVAL_TOP_K, MMR_TOP_K, MMR_LAMBDA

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

def retrieve(question, k=RETRIEVAL_TOP_K):

    query_vector = embed_query(question)

    distances, indices = index.search(
        query_vector,
        k,
    )

    # ----------------------------------
    # Remove invalid indices
    # ----------------------------------

    candidate_indices = [
        idx
        for idx in indices[0]
        if idx != -1
    ]

    # ----------------------------------
    # Get candidate embeddings
    # ----------------------------------

    candidate_embeddings = embeddings[candidate_indices]

    # ----------------------------------
    # Apply MMR
    # ----------------------------------

    selected_indices = maximal_marginal_relevance(
        query_embedding=query_vector[0],
        candidate_embeddings=candidate_embeddings,
        candidate_indices=candidate_indices,
        k=MMR_TOP_K,
        lambda_param=MMR_LAMBDA,
    )
    
    print("MMR Selected:", selected_indices)

    # ----------------------------------
    # Build final results
    # ----------------------------------

    results = []

    for idx in selected_indices:

        chunk = metadata[idx].copy()

        score = float(
            np.dot(
                embeddings[idx],
                query_vector[0],
            )
        )

        chunk["score"] = score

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