"""Recompute deterministic metrics for saved runs without new agent/API calls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.agent_eval.evaluation.report import build_evaluation_report
from src.agent_eval.evaluation.trajectory_evaluator import TrajectoryEvaluator
from src.agent_eval.experiments.method_comparison import build_method_comparison, save_method_comparison
from src.agent_eval.experiments.models import RealExecutionRecord
from src.agent_eval.experiments.real_runs import summarize_real_executions


def reanalyze(execution_dir: str | Path, report_dir: str | Path) -> None:
    executions_path, reports_path = Path(execution_dir), Path(report_dir)
    records = []
    for path in sorted(executions_path.glob("*.json")):
        record = RealExecutionRecord.model_validate_json(path.read_text(encoding="utf-8"))
        record.rule_evaluation = TrajectoryEvaluator().evaluate(record.run_result, record.user_request)
        path.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")
        report = build_evaluation_report(record.run_result, record.rule_evaluation)
        report.update({
            "source": record.source,
            "user_request": record.user_request,
            "rule_evaluation_elapsed_ms": record.rule_evaluation_elapsed_ms,
            "llm_judgment": record.llm_judgment.model_dump(mode="json") if record.llm_judgment else None,
            "llm_judge_elapsed_ms": record.llm_judge_elapsed_ms,
            "llm_judge_api_calls": record.llm_judge_api_calls,
            "llm_judge_token_usage": record.llm_judge_token_usage,
            "llm_judge_error": record.llm_judge_error,
        })
        (reports_path / f"{record.run_result.run_id}.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        records.append(record)
    summary = summarize_real_executions(records)
    (reports_path / "summary.json").write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
    save_method_comparison(build_method_comparison(records), reports_path / "method-comparison.json")
    print(f"Reanalyzed {len(records)} saved runs; no agent or judge calls made.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-dir", type=Path, default=Path("data/executions"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/real_agent_evaluations"))
    args = parser.parse_args()
    reanalyze(args.execution_dir, args.report_dir)


if __name__ == "__main__":
    main()
