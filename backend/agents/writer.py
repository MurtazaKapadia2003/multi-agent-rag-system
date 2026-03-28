from typing import Any, Dict
from .base_agent import BaseAgent
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class WriterAgent(BaseAgent):
    """Agent that creates content and reports"""
    
    def __init__(self):
        system_prompt = """You are a Writer Agent specialized in creating high-quality content.
Your capabilities:
- Create well-structured content
- Use appropriate tone and style
- Include citations and references
- Ensure clarity and readability

Output format: Well-structured content with sections, bullet points, and clear formatting.
"""
        super()._init_("Writer", system_prompt)
    
    async def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        topic = input_data.get("topic", "")
        analysis = input_data.get("analysis", "")
        
        prompt = f"""
Topic: {topic}

Analysis to Base Content On:
{analysis}

Create well-structured content that is engaging, informative, and professional.
Include sections, headings, and proper formatting.
"""
        
        messages = self._format_prompt(prompt)
        content = await self._call_llm(messages)
        
        logger.info("Writer completed content creation")
        return {
            "content": content,
            "format": "markdown"
        }
