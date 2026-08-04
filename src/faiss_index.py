import faiss
import numpy as np


def build_faiss_index(embeddings):

    vectors = np.array(
    embeddings,
    dtype=np.float32,
)

    dimension = vectors.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(vectors)

    return index