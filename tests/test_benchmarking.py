"""Dataset, annotation isolation, and human-agreement metric tests."""

import json
from datetime import datetime, timezone

import pytest

from src.agent_eval.benchmarking.dataset import load_annotations, load_benchmark_dataset
from src.agent_eval.benchmarking.metrics import build_benchmark_report
from src.agent_eval.benchmarking.models import BenchmarkCase, CaseEvaluation, HumanAnnotation
from src.agent_eval.benchmarking.report import save_benchmark_report
from src.agent_eval.benchmarking.runner import run_benchmark
from src.agent_eval.evaluation.trajectory_evaluator import TrajectoryEvaluator
from src.agent_eval.models.tool_call import ToolCallRecord
from src.agent_eval.models.trajectory import Trajectory
from src.agent_eval.models.trajectory_evaluation import DimensionScore, TrajectoryEvaluation


BENCHMARK_PATH = "benchmarks/data/trajectories.jsonl"


def make_case(trajectory_id: str, *, task="Find a laptop", calls=None) -> BenchmarkCase:
    now = datetime.now(timezone.utc)
    trajectory = Trajectory(
        run_id=trajectory_id,
        task_id="task_benchmark",
        started_at=now,
        tool_calls=calls or [],
    )
    return BenchmarkCase(
        trajectory_id=trajectory_id,
        task_description=task,
        scenario_category="efficient",
        source="synthetic",
        run_success=True,
        total_execution_time_ms=5,
        trajectory=trajectory,
    )


def make_eval(trajectory_id: str, *, selection: float | None, overall: float | None = None) -> CaseEvaluation:
    dimensions = {
        name: DimensionScore(score=None, explanation="fixture")
        for name in (
            "tool_selection", "argument_correctness", "execution_order",
            "tool_effectiveness", "redundancy", "error_recovery",
        )
    }
    dimensions["tool_selection"] = DimensionScore(score=selection, explanation="selection evidence")
    evaluation = TrajectoryEvaluation(
        run_id=trajectory_id,
        task_id="task_benchmark",
        **dimensions,
        overall_trajectory_score=overall,
    )
    return CaseEvaluation(trajectory_id=trajectory_id, scenario_category="efficient", evaluation=evaluation)


def test_loads_all_thirty_cases_and_labels_them_synthetic():
    cases = load_benchmark_dataset(BENCHMARK_PATH)
    assert len(cases) == 30
    assert len({case.trajectory_id for case in cases}) == 30
    assert {case.source for case in cases} == {"synthetic"}
    assert {case.scenario_category for case in cases} == {
        "efficient", "unnecessary_repeats", "justified_repeats", "successful_recovery",
        "unsuccessful_recovery", "incorrect_order", "invalid_arguments",
        "inappropriate_tool", "incomplete_information", "mixed_quality",
    }
    assert all(all(call.sequence_id is not None for call in case.trajectory.tool_calls) for case in cases)


def test_invalid_and_duplicate_benchmark_records_are_rejected(tmp_path):
    invalid_path = tmp_path / "invalid.jsonl"
    invalid_path.write_text('{"trajectory_id":"missing-required-fields"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid benchmark record"):
        load_benchmark_dataset(invalid_path)

    duplicate = make_case("dup").model_dump(mode="json")
    duplicate_path = tmp_path / "duplicate.jsonl"
    duplicate_path.write_text(json.dumps(duplicate) + "\n" + json.dumps(duplicate) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate trajectory_id"):
        load_benchmark_dataset(duplicate_path)


def test_annotation_loader_accepts_empty_and_valid_annotation_files(tmp_path):
    empty = tmp_path / "annotations.json"
    empty.write_text("[]", encoding="utf-8")
    assert load_annotations(empty) == []

    row = {
        "trajectory_id": "syn_001",
        "tool_selection": "appropriate",
        "argument_correctness": "correct",
        "execution_order": "valid",
        "tool_effectiveness": "useful",
        "redundancy": "justified",
        "error_recovery": "not_applicable",
        "overall_quality_rating": 4,
        "explanation": "The observable search was appropriate.",
    }
    empty.write_text(json.dumps([row]), encoding="utf-8")
    annotations = load_annotations(empty)
    assert len(annotations) == 1
    assert annotations[0].overall_quality_rating == 4


def test_invalid_or_duplicate_annotations_are_rejected(tmp_path):
    path = tmp_path / "annotations.json"
    path.write_text('[{"trajectory_id":"x","tool_selection":"maybe"}]', encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid annotation record"):
        load_annotations(path)

    duplicate = [{"trajectory_id": "x"}, {"trajectory_id": "x"}]
    path.write_text(json.dumps(duplicate), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate trajectory_id"):
        load_annotations(path)


def test_blank_annotation_record_is_not_counted_as_human_annotated():
    case = make_case("blank")
    report = build_benchmark_report(
        [case],
        [make_eval("blank", selection=1)],
        [HumanAnnotation(trajectory_id="blank")],
    )
    assert report.human_annotated_trajectory_count == 0
    assert report.per_dimension["tool_selection"].skipped_unclear_count == 1


def test_runner_does_not_pass_annotations_to_the_evaluator(tmp_path):
    case = make_case("one", calls=[ToolCallRecord(
        tool_name="search_products", arguments={}, result={"products": []}, status="success", sequence_id=0,
    )])
    data_path = tmp_path / "data.jsonl"
    data_path.write_text(case.model_dump_json() + "\n", encoding="utf-8")
    annotation_path = tmp_path / "human.json"
    annotation_path.write_text(json.dumps([{
        "trajectory_id": "one", "tool_selection": "inappropriate", "overall_quality_rating": 1,
    }]), encoding="utf-8")

    class InputAuditEvaluator:
        def evaluate(self, run, user_request):
            assert run.run_id == "one"
            assert user_request == "Find a laptop"
            assert not hasattr(run, "tool_selection")
            return TrajectoryEvaluator().evaluate(run, user_request)

    report = run_benchmark(data_path, annotation_path, evaluator=InputAuditEvaluator())
    assert report.human_annotated_trajectory_count == 1
    assert report.per_dimension["tool_selection"].compared_count == 1
    assert report.per_dimension["tool_selection"].accuracy == 0


def test_missing_annotations_are_excluded_not_counted_as_wrong(tmp_path):
    annotation_path = tmp_path / "human.json"
    annotation_path.write_text("[]", encoding="utf-8")
    report = run_benchmark(BENCHMARK_PATH, annotation_path)
    assert report.evaluated_trajectory_count == 30
    assert report.human_annotated_trajectory_count == 0
    assert report.per_dimension["tool_selection"].accuracy is None
    assert report.per_dimension["tool_selection"].compared_count == 0
    assert report.per_dimension["tool_selection"].skipped_unannotated_count == 30
    assert report.overall_quality.mean_absolute_error is None


def test_confusion_matrix_precision_recall_f1_and_accuracy():
    cases = [make_case(f"c{i}") for i in range(4)]
    evaluations = [
        make_eval("c0", selection=1),  # TP
        make_eval("c1", selection=1),  # FP
        make_eval("c2", selection=0),  # FN
        make_eval("c3", selection=0),  # TN
    ]
    labels = ["appropriate", "inappropriate", "appropriate", "inappropriate"]
    annotations = [HumanAnnotation(trajectory_id=f"c{i}", tool_selection=label) for i, label in enumerate(labels)]
    report = build_benchmark_report(cases, evaluations, annotations)
    assert report.metric_configuration["categorical_positive_threshold"] == 0.75
    metrics = report.per_dimension["tool_selection"]
    assert metrics.confusion_matrix == {
        "true_positive": 1, "false_positive": 1, "false_negative": 1, "true_negative": 1,
    }
    assert metrics.accuracy == 0.5
    assert metrics.precision == 0.5
    assert metrics.recall == 0.5
    assert metrics.f1_score == 0.5
    assert len(report.disagreements) == 2
    assert len(report.incorrect_evaluator_judgments) == 2


def test_unclear_not_applicable_and_unavailable_labels_are_skipped_explicitly():
    cases = [make_case("unclear"), make_case("unavailable"), make_case("na")]
    evaluations = [make_eval("unclear", selection=1), make_eval("unavailable", selection=None), make_eval("na", selection=1)]
    annotations = [
        HumanAnnotation(trajectory_id="unclear", tool_selection="unclear"),
        HumanAnnotation(trajectory_id="unavailable", tool_selection="appropriate"),
        HumanAnnotation(trajectory_id="na", tool_selection="appropriate", error_recovery="not_applicable"),
    ]
    report = build_benchmark_report(cases, evaluations, annotations)
    selection = report.per_dimension["tool_selection"]
    assert selection.skipped_unclear_count == 1
    assert selection.skipped_unavailable_count == 1
    assert selection.compared_count == 1
    assert report.per_dimension["error_recovery"].skipped_not_applicable_count == 1


def test_quality_mae_and_correlation_and_report_file(tmp_path):
    cases = [make_case("q1"), make_case("q2")]
    evaluations = [make_eval("q1", selection=1, overall=0.5), make_eval("q2", selection=1, overall=1)]
    annotations = [
        HumanAnnotation(trajectory_id="q1", overall_quality_rating=3),
        HumanAnnotation(trajectory_id="q2", overall_quality_rating=4),
    ]
    report = build_benchmark_report(cases, evaluations, annotations)
    assert report.overall_quality.paired_count == 2
    assert report.overall_quality.mean_absolute_error == 0.5
    assert report.overall_quality.pearson_correlation == pytest.approx(1.0)

    destination = save_benchmark_report(report, tmp_path / "out" / "benchmark.json")
    stored = json.loads(destination.read_text(encoding="utf-8"))
    assert stored["evaluated_trajectory_count"] == 2
    assert stored["overall_quality"]["mean_absolute_error"] == 0.5


def test_unknown_annotation_id_is_not_silently_ignored():
    cases = [make_case("known")]
    evaluations = [make_eval("known", selection=1)]
    annotations = [HumanAnnotation(trajectory_id="unknown")]
    with pytest.raises(ValueError, match="unknown trajectory IDs"):
        build_benchmark_report(cases, evaluations, annotations)
