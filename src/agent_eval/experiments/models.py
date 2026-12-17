"""Schemas for stored real-agent executions and aggregate summaries."""

from typing import Any

from pydantic import BaseModel, Field

from src.agent_eval.models.run_result import RunResult
from src.agent_eval.models.trajectory_evaluation import LLMJudgeResult, TrajectoryEvaluation


class ExperimentTask(BaseModel):
    task_id: str
    user_request: str


class RealExecutionRecord(BaseModel):
    source: str = "real_agent_execution"
    task_id: str
    user_request: str
    run_result: RunResult
    rule_evaluation: TrajectoryEvaluation
    rule_evaluation_elapsed_ms: float = Field(ge=0)
    llm_judgment: LLMJudgeResult | None = None
    llm_judge_elapsed_ms: float | None = Field(default=None, ge=0)
    llm_judge_api_calls: int = Field(default=0, ge=0)
    llm_judge_token_usage: dict[str, int] | None = None
    llm_judge_error: str | None = None


class RealExecutionSummary(BaseModel):
    execution_count: int
    run_execution_success_count: int
    average_tool_calls_per_run: float | None = None
    tool_failure_rate: float | None = None
    average_run_execution_time_ms: float | None = None
    average_rule_evaluation_elapsed_ms: float | None = None
    average_llm_judge_elapsed_ms: float | None = None
    average_available_trajectory_quality: float | None = None
    llm_judge_api_call_count: int
    llm_judge_error_count: int
    llm_judge_token_usage_available: bool = False
    most_frequent_issues: list[dict[str, Any]] = Field(default_factory=list)
    most_repeated_tools: list[dict[str, Any]] = Field(default_factory=list)
    most_common_order_problems: list[dict[str, Any]] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
