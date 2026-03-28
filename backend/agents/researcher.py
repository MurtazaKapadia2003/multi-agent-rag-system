from typing import Any, Dict
from .base_agent import BaseAgent
from backend.rag.retriever import RAGRetriever
from backend.tools.web_search import WebSearchTool
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ResearcherAgent(BaseAgent):
    """Agent that researches information"""
    
    def __init__(self):
        system_prompt = """You are a Researcher Agent specialized in finding and retrieving information.
Your capabilities:
- Search document knowledge base
- Search the web for latest information
- Combine information from multiple sources
- Provide citations for all information
"""
        super()._init_("Researcher", system_prompt)
        self.retriever = RAGRetriever()
        self.web_search = WebSearchTool()
    
    async def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        query = input_data.get("query", "")
        use_web = input_data.get("use_web", True)
        use_documents = input_data.get("use_documents", True)
        
        research_results = {
            "sources": [],
            "findings": "",
            "citations": []
        }
        
        if use_documents:
            doc_results = self.retriever.retrieve(query, k=5)
            if doc_results:
                research_results["sources"].extend(doc_results)
        
        if use_web:
            web_results = self.web_search.search(query, max_results=3)
            if web_results:
                research_results["sources"].extend([
                    {"content": r['body'], "score": 0.8, "source": r['href']}
                    for r in web_results
                ])
        
        context = self._format_context(research_results["sources"])
        
        prompt = f"""
Research Query: {query}

Available Information:
{context}

Synthesize the key findings, include citations.
"""
        
        messages = self._format_prompt(prompt)
        research_results["findings"] = await self._call_llm(messages)
        
        logger.info(f"Researcher completed for query: {query}")
        return research_results
    
    def _format_context(self, sources: list) -> str:
        if not sources:
            return "No information found."
        
        context = ""
        for i, source in enumerate(sources, 1):
            context += f"\n[Source {i}] (Score: {source.get('score', 'N/A')})\n"
            context += f"Content: {source.get('content', '')[:500]}\n"
            if 'source' in source:
                context += f"Reference: {source['source']}\n"
        
        return context
