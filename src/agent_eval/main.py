"""Run the sample shopping task and optionally save its trajectory report."""

import argparse
import json
from pathlib import Path

from src.agent_eval.runner.run_manager import RunManager
from src.agent_eval.evaluation.llm_judge import LLMTrajectoryJudge
from src.agent_eval.evaluation.report import save_evaluation_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run and evaluate the sample shopping task.")
    parser.add_argument("--report", type=Path, help="Write the detailed evaluation report to this JSON file.")
    parser.add_argument(
        "--llm-judge",
        action="store_true",
        help="Make a live Groq call to add a structured contextual trajectory judgment.",
    )
    args = parser.parse_args()

    user_request = "Find me a laptop under 60000 with 16 GB RAM"
    manager = RunManager()
    if args.llm_judge:
        manager.llm_judge = LLMTrajectoryJudge.from_groq_environment()
    run_result = manager.run_task(task_id="task_001", user_input=user_request)
    report = manager.evaluation_report(run_result, user_request=user_request, use_llm=args.llm_judge)
    encoded_report = json.dumps(report, indent=2, default=str)
    print(encoded_report)
    if args.report:
        save_evaluation_report(report, args.report)


if __name__ == "__main__":
    main()
