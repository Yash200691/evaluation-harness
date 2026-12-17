from pydantic import BaseModel, Field
from typing import Any
from src.agent_eval.models.tool_call import ToolCallRecord
from datetime import datetime

class Trajectory(BaseModel):

    run_id: str
    task_id: str
    tool_calls: list[ToolCallRecord]=Field(default_factory=list)
    started_at: datetime
    completed_at: datetime|None=None
    final_response: str|None=None