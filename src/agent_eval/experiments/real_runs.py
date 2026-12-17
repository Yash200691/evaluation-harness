"""Execute reproducible shopping tasks and store rule/LLM evaluations."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from pydantic import TypeAdapter

from src.agent_eval.environment.mock_store import MockStore
from src.agent_eval.evaluation.llm_judge import LLMTrajectoryJudge
from src.agent_eval.evaluation.report import build_evaluation_report
from src.agent_eval.models.run_result import RunResult
from src.agent_eval.models.trajectory_evaluation import LLMJudgeResult, TrajectoryEvaluation
from src.agent_eval.runner.run_manager import RunManager
from src.agent_eval.experiments.models import ExperimentTask, RealExecutionRecord, RealExecutionSummary
from src.agent_eval.experiments.method_comparison import build_method_comparison, save_method_comparison


def load_experiment_tasks(path: str | Path) -> list[ExperimentTask]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    tasks = TypeAdapter(list[ExperimentTask]).validate_python(raw)
    task_ids = [task.task_id for task in tasks]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("Experiment task IDs must be unique")
    return tasks


def reset_shopping_environment() -> None:
    """Reset shared mock inventory/cart between sequential experiment runs."""
    from src.agent_eval.agent import tools as shopping_tool_module

    shopping_tool_module.store = MockStore()


def summarize_real_executions(records: list[RealExecutionRecord]) -> RealExecutionSummary:
    call_count = sum(len(record.run_result.trajectory.tool_calls) for record in records)
    failed_count = sum(
        call.status == "failure"
        for record in records
        for call in record.run_result.trajectory.tool_calls
    )
    total_quality = [
        record.rule_evaluation.overall_trajectory_score
        for record in records
        if record.rule_evaluation.overall_trajectory_score is not None
    ]
    issues: Counter[str] = Counter()
    repeated_tools: Counter[str] = Counter()
    order_problems: Counter[str] = Counter()
    for record in records:
        issues.update(record.rule_evaluation.issues)
        tool_names = Counter(call.tool_name for call in record.run_result.trajectory.tool_calls)
        repeated_tools.update({name: count - 1 for name, count in tool_names.items() if count > 1})
        order_problems.update(record.rule_evaluation.execution_order.issues)
    successful_judge_latencies = [
        record.llm_judge_elapsed_ms for record in records if record.llm_judge_elapsed_ms is not None
    ]
    return RealExecutionSummary(
        execution_count=len(records),
        run_execution_success_count=sum(record.run_result.success for record in records),
        average_tool_calls_per_run=(call_count / len(records)) if records else None,
        tool_failure_rate=(failed_count / call_count) if call_count else None,
        average_run_execution_time_ms=(
            sum(record.run_result.total_execution_time_ms for record in records) / len(records)
            if records else None
        ),
        average_rule_evaluation_elapsed_ms=(
            sum(record.rule_evaluation_elapsed_ms for record in records) / len(records)
            if records else None
        ),
        average_llm_judge_elapsed_ms=(
            sum(successful_judge_latencies) / len(successful_judge_latencies)
            if successful_judge_latencies else None
        ),
        average_available_trajectory_quality=(sum(total_quality) / len(total_quality)) if total_quality else None,
        llm_judge_api_call_count=sum(record.llm_judge_api_calls for record in records),
        llm_judge_error_count=sum(record.llm_judge_error is not None for record in records),
        most_frequent_issues=[{"issue": key, "count": value} for key, value in issues.most_common(10)],
        most_repeated_tools=[{"tool_name": key, "repeat_count": value} for key, value in repeated_tools.most_common(10)],
        most_common_order_problems=[{"issue": key, "count": value} for key, value in order_problems.most_common(10)],
        limitations=[
            "Run execution success indicates the graph returned; it does not establish semantic task completion.",
            "Tool failure rate uses recorded callback status and is unavailable when no calls were recorded.",
            "Token usage and monetary cost are not exposed by the structured judge response and are not estimated.",
            "LLM judge elapsed time is local wall-clock around the structured invocation, not provider-only latency.",
        ],
    )


def run_real_experiment(
    task_path: str | Path,
    *,
    execution_dir: str | Path = "data/executions",
    report_dir: str | Path = "reports/real_agent_evaluations",
    use_llm_judge: bool = False,
    limit: int | None = None,
    manager_factory: Callable[[], Any] = RunManager,
    judge_factory: Callable[[], LLMTrajectoryJudge] = LLMTrajectoryJudge.from_groq_environment,
    environment_reset: Callable[[], None] = reset_shopping_environment,
) -> tuple[list[RealExecutionRecord], RealExecutionSummary]:
    tasks = load_experiment_tasks(task_path)
    if limit is not None:
        if limit < 0:
            raise ValueError("limit must be non-negative")
        tasks = tasks[:limit]
    manager = manager_factory()
    judge = judge_factory() if use_llm_judge else None
    executions_path, reports_path = Path(execution_dir), Path(report_dir)
    executions_path.mkdir(parents=True, exist_ok=True)
    reports_path.mkdir(parents=True, exist_ok=True)

    records: list[RealExecutionRecord] = []
    for task in tasks:
        environment_reset()
        run_result: RunResult = manager.run_task(task.task_id, task.user_request)
        rule_start = time.perf_counter()
        rule_evaluation: TrajectoryEvaluation = manager.evaluate_trajectory(run_result, task.user_request)
        rule_elapsed_ms = (time.perf_counter() - rule_start) * 1000

        llm_result: LLMJudgeResult | None = None
        llm_elapsed_ms: float | None = None
        llm_api_calls = 0
        llm_error: str | None = None
        if judge is not None:
            llm_api_calls = 1
            llm_start = time.perf_counter()
            try:
                llm_result = judge.evaluate(run_result, task.user_request)
            except Exception as exc:
                llm_error = f"{type(exc).__name__}: {exc}"
            finally:
                llm_elapsed_ms = (time.perf_counter() - llm_start) * 1000

        record = RealExecutionRecord(
            task_id=task.task_id,
            user_request=task.user_request,
            run_result=run_result,
            rule_evaluation=rule_evaluation,
            rule_evaluation_elapsed_ms=rule_elapsed_ms,
            llm_judgment=llm_result,
            llm_judge_elapsed_ms=llm_elapsed_ms,
            llm_judge_api_calls=llm_api_calls,
            llm_judge_token_usage=None,
            llm_judge_error=llm_error,
        )
        records.append(record)

        run_id = run_result.run_id
        (executions_path / f"{run_id}.json").write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")
        report = build_evaluation_report(run_result, rule_evaluation)
        report.update({
            "source": record.source,
            "task_id": task.task_id,
            "user_request": task.user_request,
            "rule_evaluation_elapsed_ms": rule_elapsed_ms,
            "llm_judgment": llm_result.model_dump(mode="json") if llm_result else None,
            "llm_judge_elapsed_ms": llm_elapsed_ms,
            "llm_judge_api_calls": llm_api_calls,
            "llm_judge_token_usage": None,
            "llm_judge_error": llm_error,
        })
        (reports_path / f"{run_id}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary = summarize_real_executions(records)
    (reports_path / "summary.json").write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
    method_comparison = build_method_comparison(records)
    save_method_comparison(method_comparison, reports_path / "method-comparison.json")
    return records, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run actual shopping-agent tasks and store evaluation records.")
    parser.add_argument("--tasks", type=Path, default=Path("data/tasks/real_agent_tasks.json"))
    parser.add_argument("--execution-dir", type=Path, default=Path("data/executions"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/real_agent_evaluations"))
    parser.add_argument("--llm-judge", action="store_true", help="Also make one live Groq judge request per run.")
    parser.add_argument("--limit", type=int, help="Optionally run only the first N tasks.")
    args = parser.parse_args()
    _, summary = run_real_experiment(
        args.tasks,
        execution_dir=args.execution_dir,
        report_dir=args.report_dir,
        use_llm_judge=args.llm_judge,
        limit=args.limit,
    )
    print(summary.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
