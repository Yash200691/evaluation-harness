"""Validated benchmark case, annotation, metric, and report schemas."""

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from src.agent_eval.models.run_result import RunResult
from src.agent_eval.models.trajectory import Trajectory
from src.agent_eval.models.trajectory_evaluation import TrajectoryEvaluation


ScenarioCategory = Literal[
    "efficient",
    "unnecessary_repeats",
    "justified_repeats",
    "successful_recovery",
    "unsuccessful_recovery",
    "incorrect_order",
    "invalid_arguments",
    "inappropriate_tool",
    "incomplete_information",
    "mixed_quality",
]


class BenchmarkCase(BaseModel):
    """One recorded trajectory; source identifies synthetic vs real observations."""

    trajectory_id: str = Field(min_length=1)
    task_description: str = Field(min_length=1)
    scenario_category: ScenarioCategory
    source: Literal["synthetic", "real"]
    run_success: bool
    total_execution_time_ms: float = Field(ge=0)
    trajectory: Trajectory

    @model_validator(mode="after")
    def trajectory_ids_match(self):
        if self.trajectory.run_id != self.trajectory_id:
            raise ValueError("trajectory.run_id must match trajectory_id")
        return self

    def to_run_result(self) -> RunResult:
        """Adapt to the existing evaluator input model without annotations."""
        return RunResult(
            run_id=self.trajectory_id,
            task_id=self.trajectory.task_id,
            trajectory=self.trajectory,
            success=self.run_success,
            final_response=self.trajectory.final_response,
            total_execution_time_ms=self.total_execution_time_ms,
        )


class HumanAnnotation(BaseModel):
    """Reviewer labels kept in a separate file from evaluator input."""

    trajectory_id: str = Field(min_length=1)
    tool_selection: Literal["appropriate", "inappropriate", "unclear"] = "unclear"
    argument_correctness: Literal["correct", "incorrect", "unclear"] = "unclear"
    execution_order: Literal["valid", "invalid", "unclear"] = "unclear"
    tool_effectiveness: Literal["useful", "not_useful", "unclear"] = "unclear"
    redundancy: Literal["justified", "unnecessary", "unclear"] = "unclear"
    error_recovery: Literal["successful", "unsuccessful", "not_applicable", "unclear"] = "unclear"
    overall_quality_rating: int | None = Field(default=None, ge=1, le=5)
    explanation: str = ""
    reviewer_id: str | None = None


class CaseEvaluation(BaseModel):
    trajectory_id: str
    scenario_category: ScenarioCategory
    evaluation: TrajectoryEvaluation


class CategoricalMetrics(BaseModel):
    positive_label: str
    negative_label: str
    compared_count: int = 0
    skipped_unannotated_count: int = 0
    skipped_unclear_count: int = 0
    skipped_not_applicable_count: int = 0
    skipped_unavailable_count: int = 0
    accuracy: float | None = None
    precision: float | None = None
    recall: float | None = None
    f1_score: float | None = None
    confusion_matrix: dict[str, int] = Field(default_factory=lambda: {"true_positive": 0, "false_positive": 0, "false_negative": 0, "true_negative": 0})


class QualityRatingMetrics(BaseModel):
    paired_count: int = 0
    skipped_unannotated_count: int = 0
    skipped_missing_rating_count: int = 0
    skipped_unavailable_count: int = 0
    mean_absolute_error: float | None = None
    pearson_correlation: float | None = None
    correlation_note: str = "Correlation requires at least two pairs with variance in both rating sets."


class BenchmarkReport(BaseModel):
    dataset_source: str
    metric_configuration: dict[str, Any] = Field(default_factory=dict)
    evaluated_trajectory_count: int
    human_annotated_trajectory_count: int
    per_dimension: dict[str, CategoricalMetrics]
    overall_quality: QualityRatingMetrics
    disagreements: list[dict[str, Any]] = Field(default_factory=list)
    incorrect_evaluator_judgments: list[dict[str, Any]] = Field(default_factory=list)
    case_evaluations: list[CaseEvaluation] = Field(default_factory=list)
