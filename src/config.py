import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai

load_dotenv()

# --------------------------------------------------
# Paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
INDEX_DIR = BASE_DIR / "index"

FAISS_INDEX_PATH = INDEX_DIR / "faiss.index"
METADATA_PATH = INDEX_DIR / "metadata.pkl"
EMBEDDINGS_PATH = INDEX_DIR / "embeddings.npy"

# --------------------------------------------------
# Models
# --------------------------------------------------

EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
LLM_MODEL = "gemini-3.1-flash-lite"

# --------------------------------------------------
# Chunking
# --------------------------------------------------

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# --------------------------------------------------
# Retrieval
# --------------------------------------------------

SIMILARITY_THRESHOLD = 0.50
RETRIEVAL_TOP_K = 15
MMR_TOP_K = 5
MMR_LAMBDA = 0.7
PARENT_WINDOW = 1

# --------------------------------------------------
# Gemini Client
# --------------------------------------------------

API_KEY = os.getenv("GEMINI_API_KEY")

if API_KEY is None:
    raise ValueError("GEMINI_API_KEY not found.")

client = genai.Client(api_key=API_KEY)

print("Gemini client initialized successfully!")