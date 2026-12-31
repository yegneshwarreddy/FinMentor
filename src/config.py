from dotenv import load_dotenv
import os

load_dotenv()

OLLAMA_BASE_URL   = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL      = os.getenv("OLLAMA_MODEL", "mistral")
COLLECTION_NAME   = os.getenv("COLLECTION_NAME", "finmentor_varsity")
VECTORSTORE_PATH  = os.getenv("VECTORSTORE_PATH", "./vectorstore")
DATA_PATH         = os.getenv("DATA_PATH", "./data/varsity_docs")
TOP_K             = int(os.getenv("TOP_K", 5))
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", 0.6))
MAX_RETRIES       = int(os.getenv("MAX_RETRIES", 2))