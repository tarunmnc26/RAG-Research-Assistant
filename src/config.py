import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
SIMILARITY_THRESHOLD=0.5

if API_KEY is None:
    raise ValueError("API key not found!")

client = genai.Client(api_key=API_KEY)

print("Gemini client initialized successfully!")