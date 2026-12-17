"""Run one fixed local research trajectory through the shared evaluator."""

from __future__ import annotations

from datetime import datetime, timezone
import argparse
import json
from pathlib import Path
from uuid import uuid4

from src.agent_eval.environment.research_environment import DocumentResearchEnvironment, RESEARCH_TOOL_REGISTRY
from src.agent_eval.evaluation.trajectory_evaluator import TrajectoryEvaluator
from src.agent_eval.models.run_result import RunResult
from src.agent_eval.models.tool_call import ToolCallRecord
from src.agent_eval.models.trajectory import Trajectory


def run_research_demo() -> RunResult:
    environment = DocumentResearchEnvironment()
    run_id, task_id = str(uuid4()), "research_solar_2024"
    started = datetime.now(timezone.utc)
    calls = []
    steps = [
        ("search_documents", {"query": "solar generation 2024"}),
        ("read_document", {"document_id": "doc_solar"}),
        ("extract_information", {"document_id": "doc_solar", "question": "How much generation and what drove growth?"}),
        ("summarize_document", {"document_id": "doc_solar"}),
    ]
    for sequence_id, (name, arguments) in enumerate(steps):
        call_started = datetime.now(timezone.utc)
        result = environment.execute(name, arguments)
        completed = datetime.now(timezone.utc)
        calls.append(ToolCallRecord(
            tool_name=name, arguments=arguments, result=result,
            status="failure" if "error" in result else "success",
            error=result.get("error"), started_at=call_started, completed_at=completed,
            execution_time_ms=(completed - call_started).total_seconds() * 1000,
            sequence_id=sequence_id,
        ))
    completed = datetime.now(timezone.utc)
    trajectory = Trajectory(
        run_id=run_id, task_id=task_id, tool_calls=calls,
        started_at=started, completed_at=completed,
        final_response="Solar generation was 42 GWh in 2024; the report attributes growth to new rooftop installations.",
    )
    return RunResult(
        run_id=run_id, task_id=task_id, trajectory=trajectory, success=all(call.status == "success" for call in calls),
        final_response=trajectory.final_response,
        total_execution_time_ms=(completed - started).total_seconds() * 1000,
    )


def evaluate_research_demo():
    result = run_research_demo()
    evaluation = TrajectoryEvaluator(registry=RESEARCH_TOOL_REGISTRY).evaluate(result)
    return result, evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local simulated document-research evaluator demo.")
    parser.add_argument("--report", type=Path, default=Path("reports/research-demo-report.json"))
    args = parser.parse_args()
    run, evaluation = evaluate_research_demo()
    report = {
        "run_id": run.run_id,
        "task_id": run.task_id,
        "task_success": run.success,
        "tool_calls": [call.model_dump(mode="json") for call in run.trajectory.tool_calls],
        "trajectory_evaluation": evaluation.model_dump(mode="json"),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(args.report), "overall_trajectory_score": evaluation.overall_trajectory_score}, indent=2))


if __name__ == "__main__":
    main()
