from pydantic import BaseModel
from typing import List, Optional, Dict

class QueryRequest(BaseModel):
    query: str
    use_web: bool = True
    use_documents: bool = True

class QueryResponse(BaseModel):
    result: str
    plan: Optional[Dict] = None
    research: Optional[Dict] = None
    analysis: Optional[Dict] = None
    final_content: Optional[str] = None

class DocumentUploadResponse(BaseModel):
    message: str
    chunks_added: int
