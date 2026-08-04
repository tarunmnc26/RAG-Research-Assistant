import pickle
import faiss
from pathlib import Path
import numpy as np


BASE_DIR = Path(__file__).resolve().parent.parent
INDEX_DIR = BASE_DIR / "index"

INDEX_DIR.mkdir(exist_ok=True)


def save_index(index):

    faiss.write_index(
        index,
        str(INDEX_DIR / "faiss.index")
    )


def save_metadata(chunks):

    with open(
        INDEX_DIR / "metadata.pkl",
        "wb"
    ) as f:

        pickle.dump(chunks, f)
        
        
def load_index():

    return faiss.read_index(
        str(INDEX_DIR / "faiss.index")
    )


def load_metadata():

    with open(
        INDEX_DIR / "metadata.pkl",
        "rb"
    ) as f:

        return pickle.load(f)      
    
import numpy as np

def save_embeddings(embeddings):
    with open(INDEX_DIR / "embeddings.npy", "wb") as f:
        np.save(f, embeddings)

def load_embeddings():
    with open(INDEX_DIR / "embeddings.npy", "rb") as f:
        return np.load(f)      