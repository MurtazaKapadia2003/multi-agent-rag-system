from typing import Any, Dict
from .base_agent import BaseAgent
import json
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CoordinatorAgent(BaseAgent):
    """Main orchestrator that decomposes tasks"""
    
    def __init__(self):
        system_prompt = """You are a Coordinator Agent responsible for managing complex tasks.
Your role:
1. Analyze user requests and break them down into subtasks
2. Determine which agents should handle each subtask
3. Sequence tasks in logical order

Available Agents:
- Researcher: Searches web and retrieves information
- Analyst: Analyzes data and synthesizes insights
- Writer: Creates content and reports
- Reviewer: Quality checks and improves output

Output format (JSON):
{
    "plan": [
        {"agent": "agent_name", "task": "specific task description"},
        ...
    ],
    "reasoning": "why this plan was chosen"
}
"""
        super()._init_("Coordinator", system_prompt)
    
    async def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        user_query = input_data.get("query", "")
        
        prompt = f"""
User Query: {user_query}

Create a plan to handle this task. Break it down into specific steps for each agent.
"""
        
        messages = self._format_prompt(prompt)
        response = await self._call_llm(messages)
        
        try:
            json_start = response.find('{')
            json_end = response.rfind('}') + 1
            if json_start != -1 and json_end != -1:
                plan_data = json.loads(response[json_start:json_end])
            else:
                plan_data = {"plan": [], "reasoning": "Could not parse plan"}
            
            logger.info(f"Created plan with {len(plan_data.get('plan', []))} steps")
            return plan_data
            
        except Exception as e:
            logger.error(f"Error parsing plan: {e}")
            return {"plan": [], "reasoning": response}
