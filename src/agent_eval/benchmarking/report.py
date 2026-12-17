"""Serialize a benchmark report as reproducible, readable JSON."""

from pathlib import Path

from src.agent_eval.benchmarking.models import BenchmarkReport


def save_benchmark_report(report: BenchmarkReport, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return destination
