import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # Groq (FREE) - Primary LLM
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_MODEL = "llama-3.3-70b-versatile"
    
    # Optional OpenAI fallback
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    
    # Embeddings (FREE local)
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    
    # Vector DB
    CHROMA_DB_PATH = "./data/chroma_db"
    
    # Documents
    DOCUMENTS_PATH = "./data/documents"
    
    # App settings
    DEBUG = True
    MAX_DOCUMENTS = 100
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    
    # Search settings
    TOP_K_RESULTS = 5
    
    # Agent settings
    TEMPERATURE = 0.7
    MAX_TOKENS = 2000

config = Config()
