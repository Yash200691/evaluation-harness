"""Compose independent deterministic rules into one trajectory evaluation."""

from src.agent_eval.evaluation.argument_evaluator import ArgumentEvaluator
from src.agent_eval.evaluation.error_recovery_evaluator import ErrorRecoveryEvaluator
from src.agent_eval.evaluation.execution_order_evaluator import ExecutionOrderEvaluator
from src.agent_eval.evaluation.redundancy_evaluator import RedundancyEvaluator
from src.agent_eval.evaluation.rules_common import tool_calls_in_invocation_order
from src.agent_eval.evaluation.tool_effectiveness_evaluator import ToolEffectivenessEvaluator
from src.agent_eval.evaluation.tool_selection_evaluator import ToolSelectionEvaluator
from src.agent_eval.models.run_result import RunResult
from src.agent_eval.models.trajectory_evaluation import TrajectoryEvaluation, TrajectoryScoringWeights
from src.agent_eval.evaluation.tool_registry import ToolRegistry


class TrajectoryEvaluator:
    """Aggregate available dimension scores using configurable relative weights."""

    def __init__(
        self,
        dimension_weights: TrajectoryScoringWeights | dict[str, float] | None = None,
        *,
        registry: ToolRegistry | None = None,
    ):
        self.dimension_weights = (
            dimension_weights
            if isinstance(dimension_weights, TrajectoryScoringWeights)
            else TrajectoryScoringWeights.model_validate(dimension_weights or {})
        )
        self.registry = registry
        self.tool_selection = ToolSelectionEvaluator(registry)
        self.argument_correctness = ArgumentEvaluator(registry)
        self.execution_order = ExecutionOrderEvaluator(registry)
        self.tool_effectiveness = ToolEffectivenessEvaluator(registry)
        self.redundancy = RedundancyEvaluator(registry)
        self.error_recovery = ErrorRecoveryEvaluator(registry)

    def evaluate(self, run: RunResult, user_request: str | None = None) -> TrajectoryEvaluation:
        calls = tool_calls_in_invocation_order(run.trajectory.tool_calls)
        dimensions = {
            "tool_selection": self.tool_selection.evaluate(calls),
            "argument_correctness": self.argument_correctness.evaluate(calls, user_request),
            "execution_order": self.execution_order.evaluate(calls),
            "tool_effectiveness": self.tool_effectiveness.evaluate(calls),
            "redundancy": self.redundancy.evaluate(calls),
            "error_recovery": self.error_recovery.evaluate(calls),
        }
        weighted_available = [
            (dimensions[name].score, getattr(self.dimension_weights, name))
            for name in dimensions
            if dimensions[name].score is not None and getattr(self.dimension_weights, name) > 0
        ]
        total_weight = sum(weight for _, weight in weighted_available)
        overall_score = (
            sum(score * weight for score, weight in weighted_available) / total_weight
            if total_weight > 0 else None
        )
        issues = [issue for dimension in dimensions.values() for issue in dimension.issues]
        recommendations = []
        if issues:
            recommendations.append("Review flagged calls and use prior tool observations to avoid invalid, repeated, or out-of-order actions.")
        return TrajectoryEvaluation(
            run_id=run.run_id,
            task_id=run.task_id,
            **dimensions,
            overall_trajectory_score=overall_score,
            overall_score_weights=self.dimension_weights.model_dump(),
            issues=issues,
            recommendations=recommendations,
        )
