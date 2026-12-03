import os
from dotenv import load_dotenv

load_dotenv()

# Vector store
CHROMA_DIR = "chroma_db"
COLLECTION = "docs"

# Embeddings (runs locally, free)
# EMBED_MODEL = "all-MiniLM-L6-v2"
EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

# Chunking: experiment with these in your evaluation step
CHUNK_SIZE = 400
CHUNK_OVERLAP = 60

# Retrieval
TOP_K = 5

# LLM
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL")
LLM_MODEL = os.getenv("LLM_MODEL")