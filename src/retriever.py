import numpy as np

from embedding import model
from utils import load_index, load_metadata

index = load_index()
metadata = load_metadata()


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

def retrieve(question, k=3):

    query_vector = embed_query(question)

    distances, indices = index.search(
        query_vector,
        k,
    )

    results = []

    for score, idx in zip(distances[0], indices[0]):
        if idx != -1:
            chunk = metadata[idx].copy()
            chunk["score"] = float(score)
            results.append(chunk)

    return results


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