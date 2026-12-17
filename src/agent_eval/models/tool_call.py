from datetime import datetime

from pydantic import BaseModel
from typing import Any, Literal, Optional
class ToolCallRecord(BaseModel):
    """
    Represents a tool call in the agent evaluation framework.
    """

    tool_name: str
    arguments: dict[str, Any]
    result: Any
    status: Literal["success", "failure"]
    error: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    execution_time_ms: Optional[float] = None
    sequence_id: Optional[int] = None
