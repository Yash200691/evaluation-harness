from pydantic import BaseModel, Field
from typing import Any, Optional
from src.agent_eval.models.trajectory import Trajectory
from datetime import datetime

class RunResult(BaseModel):
    """
    Represents the result of a run in the agent evaluation framework.

    Attributes:
        run_id (str): The unique identifier for the run.
        task_id (str): The unique identifier for the task associated with the run.
        success (bool): Indicates whether the run was successful or not.
        trajectory (list[Trajectory]): The trajectory of the run.
        final_response (Any): The final response of the run, if any.
        total_execution_time_ms (float): The total execution time of the run in milliseconds.
        error (str): An optional error message if the run failed.
    """

    run_id: str
    task_id: str
    trajectory:Trajectory
    success: bool
    final_response: Any = Field(default=None, description="The final response of the run, if any.")
    total_execution_time_ms:float
    error:Optional[str] = Field(default=None, description="An optional error message if the run failed.")
    