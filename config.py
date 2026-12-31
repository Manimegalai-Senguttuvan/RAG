# Hugging Face model used to convert text into embeddings
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# OpenAI model used to generate answers
LLM_MODEL ="gpt-6-luna"

# Text splitting settings
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

# Number of relevant chunks to retrieve
RETRIEVAL_K = 4