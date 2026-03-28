from typing import Any, Dict
from .base_agent import BaseAgent
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ReviewerAgent(BaseAgent):
    """Agent that reviews and improves content"""
    
    def __init__(self):
        system_prompt = """You are a Reviewer Agent specialized in quality assurance.
Your capabilities:
- Check factual accuracy
- Improve clarity and flow
- Fix grammar and style issues
- Ensure proper citations
- Provide constructive feedback

Output format:
[Quality Score: X/10]
[Strengths]
[Areas for Improvement]
[Revised Content]
[Final Verdict]
"""
        super()._init_("Reviewer", system_prompt)
    
    async def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        content = input_data.get("content", "")
        original_query = input_data.get("original_query", "")
        
        prompt = f"""
Original Request: {original_query}

Content to Review:
{content}

Review this content for:
1. Accuracy
2. Clarity
3. Completeness
4. Quality
5. Citations

Provide a quality score and improved version if needed.
"""
        
        messages = self._format_prompt(prompt)
        review = await self._call_llm(messages)
        
        logger.info("Reviewer completed quality check")
        return {
            "review": review,
            "approved": True
        }
