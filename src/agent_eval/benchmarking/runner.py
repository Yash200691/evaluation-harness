"""Evaluate benchmark trajectories before separately joining human labels."""

from pathlib import Path
from typing import Any

from src.agent_eval.benchmarking.dataset import load_annotations, load_benchmark_dataset
from src.agent_eval.benchmarking.metrics import build_benchmark_report
from src.agent_eval.benchmarking.models import BenchmarkCase, BenchmarkReport, CaseEvaluation
from src.agent_eval.evaluation.trajectory_evaluator import TrajectoryEvaluator


def evaluate_cases(cases: list[BenchmarkCase], evaluator: Any | None = None) -> list[CaseEvaluation]:
    """Evaluate cases using only trajectory and task-description inputs."""
    if evaluator is None:
        evaluator = TrajectoryEvaluator()
    results = []
    for case in cases:
        evaluation = evaluator.evaluate(case.to_run_result(), case.task_description)
        results.append(CaseEvaluation(
            trajectory_id=case.trajectory_id,
            scenario_category=case.scenario_category,
            evaluation=evaluation,
        ))
    return results


def run_benchmark(
    dataset_path: str | Path,
    annotation_path: str | Path,
    *,
    evaluator: Any | None = None,
) -> BenchmarkReport:
    """Run deterministic evaluation first, then load labels only for scoring."""
    cases = load_benchmark_dataset(dataset_path)
    case_evaluations = evaluate_cases(cases, evaluator=evaluator)
    # Intentionally load annotations after evaluation: they are never passed
    # to the evaluator or included in BenchmarkCase.
    annotations = load_annotations(annotation_path)
    return build_benchmark_report(cases, case_evaluations, annotations)
