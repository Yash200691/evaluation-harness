"""Structured quality assessment of an observed agent trajectory."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class DimensionScore(BaseModel):
    """A normalized score (0..1), or None when evidence is insufficient."""

    score: float | None = Field(default=None, ge=0, le=1)
    explanation: str
    issues: list[str] = Field(default_factory=list)


class TrajectoryScoringWeights(BaseModel):
    """Relative weights for the overall trajectory score; defaults stay equal."""

    tool_selection: float = Field(default=1.0, ge=0)
    argument_correctness: float = Field(default=1.0, ge=0)
    execution_order: float = Field(default=1.0, ge=0)
    tool_effectiveness: float = Field(default=1.0, ge=0)
    redundancy: float = Field(default=1.0, ge=0)
    error_recovery: float = Field(default=1.0, ge=0)


class TrajectoryEvaluation(BaseModel):
    run_id: str
    task_id: str
    tool_selection: DimensionScore
    argument_correctness: DimensionScore
    execution_order: DimensionScore
    tool_effectiveness: DimensionScore
    redundancy: DimensionScore
    error_recovery: DimensionScore
    overall_trajectory_score: float | None = Field(default=None, ge=0, le=1)
    overall_score_weights: dict[str, float] = Field(default_factory=dict)
    issues: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    llm_judgment: dict[str, Any] | None = None
    llm_error: str | None = None


class TrajectoryComparison(BaseModel):
    task_id: str
    evaluations: list[TrajectoryEvaluation]
    winner_run_id: str | None = None
    ranking: list[str] = Field(default_factory=list)
    component_scores: dict[str, dict[str, float | None]] = Field(default_factory=dict)
    composite_scores: dict[str, float | None] = Field(default_factory=dict)
    tool_call_counts: dict[str, int] = Field(default_factory=dict)
    explanation: str


class JudgeFinding(BaseModel):
    category: Literal["tool_selection", "argument_correctness", "execution_order", "tool_effectiveness", "redundancy", "error_recovery", "other"]
    severity: Literal["low", "medium", "high"]
    explanation: str
    recommendation: str | None = None


class DimensionJudgment(BaseModel):
    """LLM classification for side-by-side method comparison."""

    category: Literal["tool_selection", "argument_correctness", "execution_order", "tool_effectiveness", "redundancy", "error_recovery"]
    judgment: Literal["positive", "negative", "unclear"]
    explanation: str


class LLMJudgeResult(BaseModel):
    findings: list[JudgeFinding] = Field(default_factory=list)
    dimension_judgments: list[DimensionJudgment] = Field(default_factory=list)
    overall_quality_rating: int | None = Field(default=None, ge=1, le=5)
    summary: str
