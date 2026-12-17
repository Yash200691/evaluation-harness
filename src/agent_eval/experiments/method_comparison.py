"""Side-by-side rule/LLM comparisons for stored real trajectory runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from src.agent_eval.experiments.models import RealExecutionRecord


DIMENSIONS = (
    "tool_selection", "argument_correctness", "execution_order",
    "tool_effectiveness", "redundancy", "error_recovery",
)
RULE_POSITIVE_THRESHOLD = 0.75


class DimensionAgreement(BaseModel):
    paired_count: int = 0
    skipped_rule_unavailable: int = 0
    skipped_llm_unavailable_or_unclear: int = 0
    agreement_count: int = 0
    disagreement_count: int = 0
    agreement_rate: float | None = None
    confusion_matrix: dict[str, int] = Field(default_factory=lambda: {
        "both_positive": 0,
        "rule_positive_llm_negative": 0,
        "rule_negative_llm_positive": 0,
        "both_negative": 0,
    })


class MethodComparisonReport(BaseModel):
    record_count: int
    rule_llm_comparable_run_count: int
    human_annotated_benchmark_count: int = 0
    human_comparison_available: bool = False
    rule_positive_threshold: float = RULE_POSITIVE_THRESHOLD
    per_dimension: dict[str, DimensionAgreement]
    overall_quality_paired_count: int = 0
    overall_quality_mean_absolute_error: float | None = None
    overall_quality_pearson_correlation: float | None = None
    average_rule_evaluation_elapsed_ms: float | None = None
    average_llm_judge_elapsed_ms: float | None = None
    llm_judge_api_call_count: int = 0
    llm_judge_error_count: int = 0
    llm_judge_token_usage_available: bool = False
    disagreements: list[dict[str, Any]] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


def _pearson(first: list[float], second: list[float]) -> float | None:
    if len(first) < 2:
        return None
    first_mean, second_mean = sum(first) / len(first), sum(second) / len(second)
    first_delta = [value - first_mean for value in first]
    second_delta = [value - second_mean for value in second]
    first_var = sum(value * value for value in first_delta)
    second_var = sum(value * value for value in second_delta)
    if first_var == 0 or second_var == 0:
        return None
    return sum(a * b for a, b in zip(first_delta, second_delta)) / (first_var * second_var) ** 0.5


def build_method_comparison(records: list[RealExecutionRecord], *, human_annotated_benchmark_count: int = 0) -> MethodComparisonReport:
    per_dimension: dict[str, DimensionAgreement] = {}
    disagreements: list[dict[str, Any]] = []
    comparable_runs: set[str] = set()
    rule_ratings: list[float] = []
    llm_ratings: list[float] = []

    for dimension in DIMENSIONS:
        paired = skipped_rule = skipped_llm = agrees = disagrees = 0
        matrix = {"both_positive": 0, "rule_positive_llm_negative": 0, "rule_negative_llm_positive": 0, "both_negative": 0}
        for record in records:
            rule_score = getattr(record.rule_evaluation, dimension).score
            llm_dimensions = record.llm_judgment.dimension_judgments if record.llm_judgment else []
            llm_matches = [item for item in llm_dimensions if item.category == dimension]
            if rule_score is None:
                skipped_rule += 1
                continue
            if not llm_matches or llm_matches[-1].judgment == "unclear":
                skipped_llm += 1
                continue
            rule_label = "positive" if rule_score >= RULE_POSITIVE_THRESHOLD else "negative"
            llm_label = llm_matches[-1].judgment
            paired += 1
            comparable_runs.add(record.run_result.run_id)
            cell = {
                ("positive", "positive"): "both_positive",
                ("positive", "negative"): "rule_positive_llm_negative",
                ("negative", "positive"): "rule_negative_llm_positive",
                ("negative", "negative"): "both_negative",
            }[(rule_label, llm_label)]
            matrix[cell] += 1
            if rule_label == llm_label:
                agrees += 1
            else:
                disagrees += 1
                disagreements.append({
                    "run_id": record.run_result.run_id,
                    "task_id": record.task_id,
                    "dimension": dimension,
                    "rule_label": rule_label,
                    "rule_score": rule_score,
                    "llm_label": llm_label,
                    "llm_explanation": llm_matches[-1].explanation,
                })
        per_dimension[dimension] = DimensionAgreement(
            paired_count=paired,
            skipped_rule_unavailable=skipped_rule,
            skipped_llm_unavailable_or_unclear=skipped_llm,
            agreement_count=agrees,
            disagreement_count=disagrees,
            agreement_rate=agrees / paired if paired else None,
            confusion_matrix=matrix,
        )

    for record in records:
        score = record.rule_evaluation.overall_trajectory_score
        rating = record.llm_judgment.overall_quality_rating if record.llm_judgment else None
        if score is not None and rating is not None:
            rule_ratings.append(1 + 4 * score)
            llm_ratings.append(float(rating))
    mae = (
        sum(abs(rule - llm) for rule, llm in zip(rule_ratings, llm_ratings)) / len(rule_ratings)
        if rule_ratings else None
    )
    rule_times = [record.rule_evaluation_elapsed_ms for record in records]
    judge_times = [record.llm_judge_elapsed_ms for record in records if record.llm_judge_elapsed_ms is not None]
    return MethodComparisonReport(
        record_count=len(records),
        rule_llm_comparable_run_count=len(comparable_runs),
        human_annotated_benchmark_count=human_annotated_benchmark_count,
        # This report only compares rules with the LLM judge. It does not load
        # or score annotation rows, so a count alone is not evidence of a
        # completed human comparison.
        human_comparison_available=False,
        per_dimension=per_dimension,
        overall_quality_paired_count=len(rule_ratings),
        overall_quality_mean_absolute_error=mae,
        overall_quality_pearson_correlation=_pearson(rule_ratings, llm_ratings),
        average_rule_evaluation_elapsed_ms=sum(rule_times) / len(rule_times) if rule_times else None,
        average_llm_judge_elapsed_ms=sum(judge_times) / len(judge_times) if judge_times else None,
        llm_judge_api_call_count=sum(record.llm_judge_api_calls for record in records),
        llm_judge_error_count=sum(record.llm_judge_error is not None for record in records),
        llm_judge_token_usage_available=any(record.llm_judge_token_usage is not None for record in records),
        disagreements=disagreements,
        limitations=[
            "Rule/LLM agreement is not human accuracy; human-annotated benchmark cases are currently absent.",
            "Categorical agreement uses the documented 0.75 rule-score threshold and the LLM's explicit dimension labels.",
            "Token usage and cost are omitted because the structured ChatGroq response exposes no usage metadata here.",
            "Elapsed judge time includes client overhead and local structured parsing, not provider-only latency.",
        ],
    )


def save_method_comparison(report: MethodComparisonReport, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return destination
