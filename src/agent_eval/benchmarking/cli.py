"""Command-line entry point for trajectory benchmark execution."""

import argparse
from pathlib import Path

from src.agent_eval.benchmarking.runner import run_benchmark
from src.agent_eval.benchmarking.report import save_benchmark_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare trajectory evaluator judgments with human annotations.")
    parser.add_argument("--dataset", type=Path, default=Path("benchmarks/data/trajectories.jsonl"))
    parser.add_argument("--annotations", type=Path, default=Path("benchmarks/annotations/human_annotations.json"))
    parser.add_argument("--report", type=Path, default=Path("reports/benchmark-report.json"))
    args = parser.parse_args()

    report = run_benchmark(args.dataset, args.annotations)
    save_benchmark_report(report, args.report)
    print(report.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
