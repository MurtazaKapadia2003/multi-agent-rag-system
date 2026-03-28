from duckduckgo_search import DDGS
from typing import List, Dict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class WebSearchTool:
    def _init_(self):
        self.ddgs = DDGS()
    
    def search(self, query: str, max_results: int = 5) -> List[Dict]:
        try:
            results = []
            for result in self.ddgs.text(query, max_results=max_results):
                results.append({
                    'title': result.get('title', ''),
                    'body': result.get('body', ''),
                    'href': result.get('href', '')
                })
            
            logger.info(f"Web search returned {len(results)} results for: {query}")
            return results
        
        except Exception as e:
            logger.error(f"Web search error: {e}")
            return []
    
    def format_results(self, results: List[Dict]) -> str:
        if not results:
            return "No search results found."
        
        formatted = []
        for i, result in enumerate(results, 1):
            formatted.append(f"{i}. {result['title']}\n   {result['body']}\n   Source: {result['href']}")
        
        return "\n\n".join(formatted)
