from typing import Any, Dict
from .base_agent import BaseAgent
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AnalystAgent(BaseAgent):
    """Agent that analyzes information and provides insights"""
    
    def __init__(self):
        system_prompt = """You are an Analyst Agent specialized in analyzing information and extracting insights.
Your capabilities:
- Synthesize information from multiple sources
- Identify patterns and trends
- Provide structured analysis
- Highlight key takeaways

Output format:
[Executive Summary]
[Key Findings]
[Patterns & Trends]
[Recommendations]
"""
        super()._init_("Analyst", system_prompt)
    
    async def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        query = input_data.get("query", "")
        research_findings = input_data.get("research_findings", "")
        
        prompt = f"""
Original Query: {query}

Research Findings to Analyze:
{research_findings}

Provide a comprehensive analysis with key insights, patterns, and recommendations.
"""
        
        messages = self._format_prompt(prompt)
        analysis = await self._call_llm(messages)
        
        logger.info("Analyst completed analysis")
        return {
            "analysis": analysis,
            "confidence": "High"
        }
