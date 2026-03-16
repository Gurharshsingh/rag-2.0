import os

# Project Roots
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")

# Chunking Parameters (Phase 2)
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

# Retrieval & Vector DB (Phases 3 & 4)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
COLLECTION_NAME = "rag2_minilm_docs"

# Reranking (Phase 8)
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TOP_K_RETRIEVAL = 20
TOP_K_RERANKED = 5

# LLM Inference (Phase 10)
LLM_MODEL = "llama3.2:1b" # Assuming Ollama local execution
USE_LLMLINGUA = False # Disable by default to prevent OOM crashing
