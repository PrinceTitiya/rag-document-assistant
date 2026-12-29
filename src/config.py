# src/config.py

import os
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = "data/raw"
VECTORSTORE_DIR = "data/vectorstore"
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
LLM_MODEL_NAME = "openai/gpt-oss-120b"
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
