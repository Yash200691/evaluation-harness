from pydantic import BaseModel, Field,model_validator
from typing import Any
from src.agent_eval.models.run_result import RunResult

class EvaluationResult(BaseModel):
   run_id: str
   task_id: str
   tool_call_count:int
   successful_tool_calls:int
   failed_tool_calls:int
   tool_efficiency:float
   execution_time_ms:float
   task_success:bool
   failure_reason: str | None = None