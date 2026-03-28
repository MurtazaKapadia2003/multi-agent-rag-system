import os
from typing import List
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DocumentLoader:
    def __init__(self, documents_path: str):
        self.documents_path = documents_path
        
    def load_pdf(self, file_path: str) -> List[Document]:
        try:
            loader = PyPDFLoader(file_path)
            documents = loader.load()
            logger.info(f"Loaded {len(documents)} pages from {file_path}")
            return documents
        except Exception as e:
            logger.error(f"Error loading PDF {file_path}: {e}")
            return []
    
    def load_text(self, file_path: str) -> List[Document]:
        try:
            loader = TextLoader(file_path, encoding='utf-8')
            documents = loader.load()
            logger.info(f"Loaded {len(documents)} documents from {file_path}")
            return documents
        except Exception as e:
            logger.error(f"Error loading TXT {file_path}: {e}")
            return []
    
    def load_all_documents(self) -> List[Document]:
        all_docs = []
        
        if not os.path.exists(self.documents_path):
            os.makedirs(self.documents_path)
            return all_docs
        
        for filename in os.listdir(self.documents_path):
            file_path = os.path.join(self.documents_path, filename)
            
            if filename.endswith('.pdf'):
                docs = self.load_pdf(file_path)
            elif filename.endswith('.txt'):
                docs = self.load_text(file_path)
            else:
                continue
                
            all_docs.extend(docs)
        
        logger.info(f"Total documents loaded: {len(all_docs)}")
        return all_docs
