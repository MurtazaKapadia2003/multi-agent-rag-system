from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from langchain_groq import ChatGroq
from backend.config import config
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BaseAgent(ABC):
    """Base class for all agents"""
    
    def _init_(self, name: str, system_prompt: str):
        self.name = name
        self.system_prompt = system_prompt
        
        self.llm = ChatGroq(
            api_key=config.GROQ_API_KEY,
            model=config.GROQ_MODEL,
            temperature=config.TEMPERATURE,
            max_tokens=config.MAX_TOKENS
        )
        
        logger.info(f"Initialized agent: {name}")
    
    @abstractmethod
    async def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        pass
    
    def _format_prompt(self, user_message: str, context: Optional[str] = None) -> List[Dict]:
        messages = [{"role": "system", "content": self.system_prompt}]
        
        if context:
            messages.append({"role": "user", "content": f"Context:\n{context}\n\nTask: {user_message}"})
        else:
            messages.append({"role": "user", "content": user_message})
        
        return messages
    
    async def _call_llm(self, messages: List[Dict]) -> str:
        try:
            from langchain_core.messages import SystemMessage, HumanMessage
            
            lc_messages = []
            for msg in messages:
                if msg["role"] == "system":
                    lc_messages.append(SystemMessage(content=msg["content"]))
                else:
                    lc_messages.append(HumanMessage(content=msg["content"]))
            
            response = await self.llm.ainvoke(lc_messages)
            return response.content
        
        except Exception as e:
            logger.error(f"LLM call error: {e}")
            return f"Error: {str(e)}"
