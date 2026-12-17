"""Agreement metrics between rule evaluations and independent annotations."""

from __future__ import annotations

from src.agent_eval.benchmarking.models import (
    BenchmarkCase,
    BenchmarkReport,
    CaseEvaluation,
    CategoricalMetrics,
    HumanAnnotation,
    QualityRatingMetrics,
)


_DIMENSIONS = {
    "tool_selection": ("appropriate", "inappropriate"),
    "argument_correctness": ("correct", "incorrect"),
    "execution_order": ("valid", "invalid"),
    "tool_effectiveness": ("useful", "not_useful"),
    "redundancy": ("justified", "unnecessary"),
    "error_recovery": ("successful", "unsuccessful"),
}
_POSITIVE_SCORE_THRESHOLD = 0.75


def _has_human_judgment(annotation: HumanAnnotation) -> bool:
    categorical_fields = (
        "tool_selection", "argument_correctness", "execution_order",
        "tool_effectiveness", "redundancy", "error_recovery",
    )
    return (
        annotation.overall_quality_rating is not None
        or bool(annotation.explanation.strip())
        or any(getattr(annotation, field) != "unclear" for field in categorical_fields)
    )


def _predicted_label(dimension: str, score: float | None) -> str | None:
    if score is None:
        return None
    positive, negative = _DIMENSIONS[dimension]
    if dimension == "redundancy":
        return positive if score >= _POSITIVE_SCORE_THRESHOLD else negative
    return positive if score >= _POSITIVE_SCORE_THRESHOLD else negative


def _dimension_metrics(
    dimension: str,
    pairs: list[tuple[CaseEvaluation, HumanAnnotation | None]],
) -> tuple[CategoricalMetrics, list[dict]]:
    positive, negative = _DIMENSIONS[dimension]
    counts = {"true_positive": 0, "false_positive": 0, "false_negative": 0, "true_negative": 0}
    compared = skipped_unannotated = skipped_unclear = skipped_not_applicable = skipped_unavailable = 0
    disagreements: list[dict] = []

    for case_result, annotation in pairs:
        if annotation is None:
            skipped_unannotated += 1
            continue
        human_label = getattr(annotation, dimension)
        if human_label == "unclear":
            skipped_unclear += 1
            continue
        if dimension == "error_recovery" and human_label == "not_applicable":
            skipped_not_applicable += 1
            continue
        score = getattr(case_result.evaluation, dimension).score
        prediction = _predicted_label(dimension, score)
        if prediction is None:
            skipped_unavailable += 1
            continue

        compared += 1
        if human_label == positive and prediction == positive:
            counts["true_positive"] += 1
        elif human_label == negative and prediction == positive:
            counts["false_positive"] += 1
        elif human_label == positive and prediction == negative:
            counts["false_negative"] += 1
        else:
            counts["true_negative"] += 1
        if human_label != prediction:
            disagreements.append({
                "trajectory_id": case_result.trajectory_id,
                "dimension": dimension,
                "human_label": human_label,
                "evaluator_label": prediction,
                "evaluator_score": score,
                "evaluator_explanation": getattr(case_result.evaluation, dimension).explanation,
            })

    accuracy = ((counts["true_positive"] + counts["true_negative"]) / compared) if compared else None
    precision_denominator = counts["true_positive"] + counts["false_positive"]
    recall_denominator = counts["true_positive"] + counts["false_negative"]
    precision = counts["true_positive"] / precision_denominator if precision_denominator else None
    recall = counts["true_positive"] / recall_denominator if recall_denominator else None
    f1_denominator = 2 * counts["true_positive"] + counts["false_positive"] + counts["false_negative"]
    f1 = 2 * counts["true_positive"] / f1_denominator if f1_denominator else None
    return CategoricalMetrics(
        positive_label=positive,
        negative_label=negative,
        compared_count=compared,
        skipped_unannotated_count=skipped_unannotated,
        skipped_unclear_count=skipped_unclear,
        skipped_not_applicable_count=skipped_not_applicable,
        skipped_unavailable_count=skipped_unavailable,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1_score=f1,
        confusion_matrix=counts,
    ), disagreements


def _pearson(x_values: list[float], y_values: list[float]) -> float | None:
    if len(x_values) < 2:
        return None
    x_mean = sum(x_values) / len(x_values)
    y_mean = sum(y_values) / len(y_values)
    x_delta = [value - x_mean for value in x_values]
    y_delta = [value - y_mean for value in y_values]
    x_sum = sum(value * value for value in x_delta)
    y_sum = sum(value * value for value in y_delta)
    if x_sum == 0 or y_sum == 0:
        return None
    return sum(x * y for x, y in zip(x_delta, y_delta)) / (x_sum * y_sum) ** 0.5


def build_benchmark_report(
    cases: list[BenchmarkCase],
    evaluations: list[CaseEvaluation],
    annotations: list[HumanAnnotation],
) -> BenchmarkReport:
    """Compare separately loaded annotations to already-produced evaluations."""
    case_ids = {case.trajectory_id for case in cases}
    evaluation_by_id = {item.trajectory_id: item for item in evaluations}
    annotation_by_id = {item.trajectory_id: item for item in annotations}
    if len(case_ids) != len(cases):
        raise ValueError("Benchmark cases must have unique trajectory IDs")
    if len(evaluation_by_id) != len(evaluations):
        raise ValueError("Evaluation results must have unique trajectory IDs")
    if len(annotation_by_id) != len(annotations):
        raise ValueError("Human annotations must have unique trajectory IDs")
    if set(evaluation_by_id) != case_ids:
        raise ValueError("Evaluation results must contain exactly one result for every benchmark case")
    unknown_annotations = set(annotation_by_id) - case_ids
    if unknown_annotations:
        raise ValueError(f"Annotations reference unknown trajectory IDs: {sorted(unknown_annotations)}")

    pairs = [(evaluation_by_id[case.trajectory_id], annotation_by_id.get(case.trajectory_id)) for case in cases]
    per_dimension: dict[str, CategoricalMetrics] = {}
    disagreements: list[dict] = []
    for dimension in _DIMENSIONS:
        per_dimension[dimension], dimension_disagreements = _dimension_metrics(dimension, pairs)
        disagreements.extend(dimension_disagreements)

    human_ratings: list[float] = []
    evaluator_ratings: list[float] = []
    skipped_unannotated = skipped_missing_rating = skipped_unavailable = 0
    for case_result, annotation in pairs:
        if annotation is None:
            skipped_unannotated += 1
            continue
        if annotation.overall_quality_rating is None:
            skipped_missing_rating += 1
            continue
        quality_score = case_result.evaluation.overall_trajectory_score
        if quality_score is None:
            skipped_unavailable += 1
            continue
        human_rating = float(annotation.overall_quality_rating)
        evaluator_rating = 1 + 4 * quality_score
        human_ratings.append(human_rating)
        evaluator_ratings.append(evaluator_rating)
        if abs(human_rating - evaluator_rating) > 1e-9:
            disagreements.append({
                "trajectory_id": case_result.trajectory_id,
                "dimension": "overall_quality_rating",
                "human_label": human_rating,
                "evaluator_label": evaluator_rating,
                "absolute_error": abs(human_rating - evaluator_rating),
            })

    mae = (
        sum(abs(human - predicted) for human, predicted in zip(human_ratings, evaluator_ratings)) / len(human_ratings)
        if human_ratings else None
    )
    quality_metrics = QualityRatingMetrics(
        paired_count=len(human_ratings),
        skipped_unannotated_count=skipped_unannotated,
        skipped_missing_rating_count=skipped_missing_rating,
        skipped_unavailable_count=skipped_unavailable,
        mean_absolute_error=mae,
        pearson_correlation=_pearson(human_ratings, evaluator_ratings),
    )
    sources = {case.source for case in cases}
    source = next(iter(sources)) if len(sources) == 1 else ("mixed" if sources else "unknown")
    return BenchmarkReport(
        dataset_source=source,
        metric_configuration={
            "categorical_positive_threshold": _POSITIVE_SCORE_THRESHOLD,
            "quality_rating_mapping": "1 + 4 * overall_trajectory_score",
            "rating_correlation": "Pearson; requires at least two paired values and nonzero variance",
            "unclear_and_unavailable_labels": "excluded from metric denominators and counted separately",
        },
        evaluated_trajectory_count=len(evaluations),
        human_annotated_trajectory_count=sum(
            case_id in annotation_by_id and _has_human_judgment(annotation_by_id[case_id])
            for case_id in case_ids
        ),
        per_dimension=per_dimension,
        overall_quality=quality_metrics,
        disagreements=disagreements,
        incorrect_evaluator_judgments=disagreements[:20],
        case_evaluations=evaluations,
    )
