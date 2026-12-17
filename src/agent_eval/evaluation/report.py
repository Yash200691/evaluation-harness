"""JSON report assembly for run metrics and trajectory quality."""

from __future__ import annotations

import json
from typing import Any
from pathlib import Path

from src.agent_eval.models.run_result import RunResult
from src.agent_eval.models.trajectory_evaluation import TrajectoryEvaluation


def build_evaluation_report(run: RunResult, evaluation: TrajectoryEvaluation) -> dict[str, Any]:
    calls = run.trajectory.tool_calls
    return {
        "run_id": run.run_id,
        "task_id": run.task_id,
        "total_tool_calls": len(calls),
        "successful_tool_calls": sum(call.status == "success" for call in calls),
        "failed_tool_calls": sum(call.status != "success" for call in calls),
        "total_execution_time_ms": run.total_execution_time_ms,
        "task_success": run.success,
        "trajectory_evaluation": evaluation.model_dump(mode="json"),
    }


def save_evaluation_report(report: dict[str, Any], path: str | Path) -> Path:
    """Serialize an assembled report as UTF-8 JSON, creating parent folders."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return destination
