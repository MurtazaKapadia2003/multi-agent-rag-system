from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import List
import os
import shutil
from backend.config import config
from backend.rag.document_loader import DocumentLoader
from backend.rag.chunking import TextChunker
from backend.rag.retriever import RAGRetriever
from backend.agents.coordinator import CoordinatorAgent
from backend.agents.researcher import ResearcherAgent
from backend.agents.analyst import AnalystAgent
from backend.agents.writer import WriterAgent
from backend.agents.reviewer import ReviewerAgent
from backend.models.schemas import QueryRequest, QueryResponse, DocumentUploadResponse
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Multi-Agent RAG System")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

document_loader = DocumentLoader(config.DOCUMENTS_PATH)
chunker = TextChunker(config.CHUNK_SIZE, config.CHUNK_OVERLAP)
retriever = RAGRetriever()
coordinator = CoordinatorAgent()
researcher = ResearcherAgent()
analyst = AnalystAgent()
writer = WriterAgent()
reviewer = ReviewerAgent()

@app.get("/")
async def root():
    return {"message": "Multi-Agent RAG System API", "status": "running"}

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)) -> DocumentUploadResponse:
    try:
        file_path = os.path.join(config.DOCUMENTS_PATH, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        if file.filename.endswith('.pdf'):
            docs = document_loader.load_pdf(file_path)
        elif file.filename.endswith('.txt'):
            docs = document_loader.load_text(file_path)
        else:
            raise HTTPException(status_code=400, detail="Unsupported file type")
        
        chunks = chunker.chunk_documents(docs)
        chunk_texts = [chunk.page_content for chunk in chunks]
        chunk_metadatas = [{"source": file.filename, "chunk": i} for i in range(len(chunks))]
        
        retriever.add_documents(chunk_texts, chunk_metadatas)
        
        return DocumentUploadResponse(
            message=f"Uploaded {file.filename} successfully",
            chunks_added=len(chunks)
        )
    
    except Exception as e:
        logger.error(f"Upload error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query", response_model=QueryResponse)
async def process_query(request: QueryRequest):
    try:
        logger.info(f"Processing query: {request.query}")
        
        plan = await coordinator.execute({"query": request.query})
        
        research = await researcher.execute({
            "query": request.query,
            "use_web": request.use_web,
            "use_documents": request.use_documents
        })
        
        analysis = await analyst.execute({
            "query": request.query,
            "research_findings": research.get("findings", "")
        })
        
        writing = await writer.execute({
            "topic": request.query,
            "analysis": analysis.get("analysis", "")
        })
        
        review = await reviewer.execute({
            "content": writing.get("content", ""),
            "original_query": request.query
        })
        
        return QueryResponse(
            result=review.get("review", ""),
            plan=plan,
            research=research,
            analysis=analysis,
            final_content=writing.get("content", "")
        )
    
    except Exception as e:
        logger.error(f"Query processing error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/documents")
async def list_documents():
    try:
        files = os.listdir(config.DOCUMENTS_PATH)
        return {"documents": files, "count": len(files)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
