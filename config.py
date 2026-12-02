"""AI StudyMate configuration.

Update MODEL_ID to match the model loaded in LM Studio
(Developer → Server → the model identifier shown there).
"""

# LM Studio OpenAI-compatible local API
LM_STUDIO_BASE_URL = "http://localhost:1234/v1"
LM_STUDIO_API_KEY = "lm-studio"

# Replace with the exact model ID shown in LM Studio after you load a model.
# Example: "qwen2.5-3b-instruct" or "qwen2.5-7b-instruct-q4_k_m"
MODEL_ID = "qwen2.5-3b-instruct"

# Generation defaults
TEMPERATURE = 0.2
MAX_TOKENS = 1024

# RAG / chunking
CHUNK_SIZE = 800          # approximate characters per chunk
CHUNK_OVERLAP = 150       # overlap between consecutive chunks
TOP_K_CHUNKS = 4          # chunks retrieved per query

# Quiz / MCQ
DEFAULT_MCQ_COUNT = 5
MAX_MCQ_COUNT = 10
