import numpy as np


def cosine_similarity(a, b):
    return np.dot(a, b)

import numpy as np


def maximal_marginal_relevance(
    query_embedding,
    candidate_embeddings,
    candidate_indices,
    k=5,
    lambda_param=0.7,
):
    """
    Select diverse and relevant chunks using Maximal Marginal Relevance (MMR).

    Parameters
    ----------
    query_embedding : np.ndarray
        Shape: (embedding_dim,)

    candidate_embeddings : np.ndarray
        Shape: (num_candidates, embedding_dim)

    candidate_indices : list[int]
        Metadata indices corresponding to candidate_embeddings.

    k : int
        Number of chunks to return.

    lambda_param : float
        Controls relevance vs diversity.
        1.0 -> only relevance
        0.0 -> only diversity
    """

    if len(candidate_indices) <= k:
        return candidate_indices

    # -----------------------------------
    # Similarity of every chunk to query
    # -----------------------------------

    query_similarities = candidate_embeddings @ query_embedding

    selected = []

    remaining = list(range(len(candidate_indices)))

    # -----------------------------------
    # Pick the most relevant chunk first
    # -----------------------------------

    first = np.argmax(query_similarities)

    selected.append(first)

    remaining.remove(first)

    # -----------------------------------
    # Select remaining chunks
    # -----------------------------------

    while len(selected) < k and remaining:

        best_score = -np.inf
        best_candidate = None

        for candidate in remaining:

            relevance = query_similarities[candidate]

            redundancy = max(
                np.dot(
                    candidate_embeddings[candidate],
                    candidate_embeddings[selected_chunk],
                )
                for selected_chunk in selected
            )

            mmr_score = (
                lambda_param * relevance
                - (1 - lambda_param) * redundancy
            )

            if mmr_score > best_score:
                best_score = mmr_score
                best_candidate = candidate

        selected.append(best_candidate)

        remaining.remove(best_candidate)

    return [int(candidate_indices[i]) for i in selected]