"""Mocked experiment and rule-vs-judge comparison coverage."""

import json
from datetime import datetime, timezone

from src.agent_eval.evaluation.trajectory_evaluator import TrajectoryEvaluator
from src.agent_eval.experiments.method_comparison import build_method_comparison, save_method_comparison
from src.agent_eval.experiments.models import RealExecutionRecord
from src.agent_eval.experiments.real_runs import run_real_experiment, summarize_real_executions
from src.agent_eval.models.run_result import RunResult
from src.agent_eval.models.tool_call import ToolCallRecord
from src.agent_eval.models.trajectory import Trajectory
from src.agent_eval.models.trajectory_evaluation import DimensionJudgment, LLMJudgeResult


def fake_run(run_id, task_id="task"):
    now = datetime.now(timezone.utc)
    trajectory = Trajectory(
        run_id=run_id,
        task_id=task_id,
        started_at=now,
        completed_at=now,
        tool_calls=[ToolCallRecord(
            tool_name="search_products",
            arguments={"category": "laptop"},
            result={"products": [{"product_id": "p1"}]},
            status="success",
            sequence_id=0,
        )],
    )
    return RunResult(
        run_id=run_id,
        task_id=task_id,
        trajectory=trajectory,
        success=True,
        final_response="Found a laptop.",
        total_execution_time_ms=100,
    )


def fake_judgment(label="positive"):
    dimensions = [
        DimensionJudgment(category=name, judgment=label, explanation="Mocked observable assessment.")
        for name in (
            "tool_selection", "argument_correctness", "execution_order",
            "tool_effectiveness", "redundancy", "error_recovery",
        )
    ]
    return LLMJudgeResult(
        findings=[], dimension_judgments=dimensions, overall_quality_rating=4, summary="Mocked summary."
    )


def test_real_runner_saves_run_and_report_artifacts_without_external_api(tmp_path):
    task_path = tmp_path / "tasks.json"
    task_path.write_text(json.dumps([
        {"task_id": "a", "user_request": "Find laptops"},
        {"task_id": "b", "user_request": "Find one laptop"},
    ]), encoding="utf-8")
    run_results = [fake_run("run-a", "a"), fake_run("run-b", "b")]

    class FakeManager:
        def run_task(self, task_id, user_request):
            result = run_results.pop(0)
            assert result.task_id == task_id
            return result

        def evaluate_trajectory(self, result, user_request):
            return TrajectoryEvaluator().evaluate(result, user_request)

    judge_calls = []

    class FakeJudge:
        def evaluate(self, result, user_request):
            judge_calls.append((result.run_id, user_request))
            return fake_judgment()

    reset_count = []
    execution_dir, report_dir = tmp_path / "runs", tmp_path / "reports"
    records, summary = run_real_experiment(
        task_path,
        execution_dir=execution_dir,
        report_dir=report_dir,
        use_llm_judge=True,
        manager_factory=FakeManager,
        judge_factory=FakeJudge,
        environment_reset=lambda: reset_count.append(True),
    )
    assert len(records) == 2
    assert len(judge_calls) == 2
    assert len(reset_count) == 2
    assert len(list(execution_dir.glob("*.json"))) == 2
    assert len(list(report_dir.glob("*.json"))) == 4  # two run reports, summary and method comparison
    assert summary.execution_count == 2
    assert summary.run_execution_success_count == 2
    assert summary.llm_judge_api_call_count == 2
    assert summary.average_tool_calls_per_run == 1
    assert all(record.llm_judge_token_usage is None for record in records)


def test_real_summary_keeps_empty_call_failure_rate_unavailable():
    record = RealExecutionRecord(
        task_id="empty",
        user_request="Respond without tools",
        run_result=RunResult(
            run_id="empty-run",
            task_id="empty",
            trajectory=Trajectory(run_id="empty-run", task_id="empty", started_at=datetime.now(timezone.utc)),
            success=True,
            total_execution_time_ms=1,
        ),
        rule_evaluation=TrajectoryEvaluator().evaluate(RunResult(
            run_id="empty-run",
            task_id="empty",
            trajectory=Trajectory(run_id="empty-run", task_id="empty", started_at=datetime.now(timezone.utc)),
            success=True,
            total_execution_time_ms=1,
        )),
        rule_evaluation_elapsed_ms=0.1,
    )
    summary = summarize_real_executions([record])
    assert summary.average_tool_calls_per_run == 0
    assert summary.tool_failure_rate is None
    assert summary.average_available_trajectory_quality is None


def test_method_comparison_reports_agreement_disagreement_latency_and_rating(tmp_path):
    run_result = fake_run("compare-run")
    rule_eval = TrajectoryEvaluator().evaluate(run_result, "Find laptops")
    judgment = fake_judgment()
    # Force a disagreement for tool selection while leaving other dimensions comparable.
    judgment.dimension_judgments[0].judgment = "negative"
    record = RealExecutionRecord(
        task_id="task",
        user_request="Find laptops",
        run_result=run_result,
        rule_evaluation=rule_eval,
        rule_evaluation_elapsed_ms=0.2,
        llm_judgment=judgment,
        llm_judge_elapsed_ms=42,
        llm_judge_api_calls=1,
    )
    report = build_method_comparison([record], human_annotated_benchmark_count=0)
    assert report.per_dimension["tool_selection"].disagreement_count == 1
    assert report.per_dimension["tool_selection"].agreement_rate == 0
    assert report.rule_llm_comparable_run_count == 1
    assert report.llm_judge_api_call_count == 1
    assert report.average_llm_judge_elapsed_ms == 42
    assert report.overall_quality_paired_count == 1
    assert report.human_comparison_available is False
    assert build_method_comparison([record], human_annotated_benchmark_count=7).human_comparison_available is False
    output = save_method_comparison(report, tmp_path / "nested" / "comparison.json")
    assert output.exists()
    assert json.loads(output.read_text(encoding="utf-8"))["record_count"] == 1
