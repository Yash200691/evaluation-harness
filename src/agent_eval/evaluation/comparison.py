"""Configurable comparison that does not penalize necessary tool-call volume."""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.agent_eval.models.trajectory_evaluation import TrajectoryComparison, TrajectoryEvaluation


class ComparisonWeights(BaseModel):
    """Relative weights; unavailable components are omitted and remaining weights renormalized."""

    dimension_scores: float = Field(default=0.70, ge=0)
    execution_time: float = Field(default=0.10, ge=0)
    call_efficiency: float = Field(default=0.10, ge=0)
    task_success: float = Field(default=0.10, ge=0)


def compare_trajectories(
    evaluations: list[TrajectoryEvaluation],
    *,
    tool_call_counts: dict[str, int] | None = None,
    execution_times_ms: dict[str, float] | None = None,
    task_success: dict[str, bool] | None = None,
    weights: ComparisonWeights | None = None,
) -> TrajectoryComparison:
    """Rank evaluations for a single task using only available evidence.

    Raw call count is returned as comparison metadata, not used as a penalty:
    necessary calls cannot be inferred from trajectory length alone. The
    call-efficiency component therefore uses the contextual redundancy score.
    """
    if not evaluations:
        raise ValueError("At least one trajectory evaluation is required")
    task_ids = {evaluation.task_id for evaluation in evaluations}
    run_ids = [evaluation.run_id for evaluation in evaluations]
    if len(task_ids) != 1:
        raise ValueError("Trajectories must belong to the same task")
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("Each trajectory must have a unique run_id")

    weights = weights or ComparisonWeights()
    counts = {key: value for key, value in (tool_call_counts or {}).items() if value >= 0}
    durations = {key: value for key, value in (execution_times_ms or {}).items() if value >= 0}
    successes = task_success or {}
    max_duration = max((durations[e.run_id] for e in evaluations if e.run_id in durations), default=None)
    component_scores: dict[str, dict[str, float | None]] = {}
    composite_scores: dict[str, float | None] = {}

    for evaluation in evaluations:
        # Redundancy is represented once as call efficiency, not also hidden in
        # the general quality mean.
        dimensions = [
            getattr(evaluation, key).score
            for key in ("tool_selection", "argument_correctness", "execution_order", "tool_effectiveness", "error_recovery")
        ]
        available_dimensions = [value for value in dimensions if value is not None]
        quality_score = sum(available_dimensions) / len(available_dimensions) if available_dimensions else None
        duration_score = None
        if evaluation.run_id in durations and max_duration is not None:
            duration_score = 1 - durations[evaluation.run_id] / max_duration if max_duration > 0 else 1.0
        call_efficiency_score = evaluation.redundancy.score
        success_score = float(successes[evaluation.run_id]) if evaluation.run_id in successes else None

        components = {
            "trajectory_quality": quality_score,
            "execution_time": duration_score,
            "call_efficiency": call_efficiency_score,
            "task_success": success_score,
        }
        component_scores[evaluation.run_id] = components
        weighted = [
            (quality_score, weights.dimension_scores),
            (duration_score, weights.execution_time),
            (call_efficiency_score, weights.call_efficiency),
            (success_score, weights.task_success),
        ]
        available_weighted = [(value, weight) for value, weight in weighted if value is not None and weight > 0]
        total_weight = sum(weight for _, weight in available_weighted)
        composite_scores[evaluation.run_id] = (
            sum(value * weight for value, weight in available_weighted) / total_weight
            if total_weight > 0 else None
        )

    ranked = sorted(
        evaluations,
        key=lambda item: composite_scores[item.run_id] if composite_scores[item.run_id] is not None else float("-inf"),
        reverse=True,
    )
    best_score = composite_scores[ranked[0].run_id]
    tied = best_score is None or sum(composite_scores[item.run_id] == best_score for item in ranked) > 1
    winner_run_id = ranked[0].run_id if len(ranked) > 1 and not tied else None
    explanation = (
        "Comparison weights are renormalized over available evidence. Call efficiency uses the redundancy score; "
        "raw tool-call count is reported for context and does not lower a trajectory by itself."
    )
    return TrajectoryComparison(
        task_id=next(iter(task_ids)),
        evaluations=evaluations,
        winner_run_id=winner_run_id,
        ranking=[item.run_id for item in ranked],
        component_scores=component_scores,
        composite_scores=composite_scores,
        tool_call_counts={run_id: counts[run_id] for run_id in run_ids if run_id in counts},
        explanation=explanation,
    )
