from typing import List, Dict
from .vector_store import VectorStore
from .embeddings import LocalEmbeddings
from backend.config import config
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGRetriever:
    def __init__(self):
        self.embeddings = LocalEmbeddings(config.EMBEDDING_MODEL)
        self.vector_store = VectorStore(config.CHROMA_DB_PATH, self.embeddings)
        self.top_k = config.TOP_K_RESULTS
    
    def retrieve(self, query: str, k: int = None) -> List[Dict]:
        if k is None:
            k = self.top_k
        
        results = self.vector_store.similarity_search(query, k)
        
        formatted_results = []
        for r in results:
            formatted_results.append({
                'content': r['content'],
                'score': r['score'],
                'source': r['metadata'].get('source', 'Unknown')
            })
        
        logger.info(f"Retrieved {len(formatted_results)} documents for query")
        return formatted_results
    
    def add_documents(self, texts: List[str], metadatas: List[Dict] = None):
        if not texts:
            return
        self.vector_store.add_documents(texts, metadatas)
    
    def get_context(self, query: str, k: int = None) -> str:
        results = self.retrieve(query, k)
        
        if not results:
            return "No relevant documents found."
        
        context_parts = []
        for i, result in enumerate(results, 1):
            context_parts.append(f"[Source {i}] (Score: {result['score']:.2f})\n{result['content']}")
        
        return "\n\n".join(context_parts)