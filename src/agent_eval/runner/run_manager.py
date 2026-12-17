from src.agent_eval.agent.shopping_agent import create_shopping_agent
from src.agent_eval.evaluation.evaluate_run import evaluate_run as evaluate_run_metrics
from src.agent_eval.logger.trajectory_logger import TrajectoryLogger
from src.agent_eval.models.run_result import RunResult
from src.agent_eval.models.trajectory import Trajectory
from src.agent_eval.models.evaluation_result import EvaluationResult
import time
from datetime import datetime, timezone
from uuid import uuid4
from src.agent_eval.evaluation.trajectory_evaluator import TrajectoryEvaluator
from src.agent_eval.evaluation.llm_judge import LLMTrajectoryJudge
from src.agent_eval.evaluation.report import build_evaluation_report

class RunManager:
    def __init__(self, agent=None, trajectory_evaluator: TrajectoryEvaluator | None = None,
                 llm_judge: LLMTrajectoryJudge | None = None):
        self.agent = agent if agent is not None else create_shopping_agent()
        self.trajectory_evaluator = trajectory_evaluator or TrajectoryEvaluator()
        self.llm_judge = llm_judge

    def create_trajectory(
    self,
    run_id: str,
    task_id: str,
    tool_calls: list,
    started_at: datetime,
    completed_at: datetime,
    final_response: str | None
) -> Trajectory:

        trajectory = Trajectory(
            run_id=run_id,
            task_id=task_id,
            tool_calls=tool_calls,
            started_at=started_at,
            completed_at=completed_at,
            final_response=final_response
        )

        return trajectory

    def create_run_result(
        self,
        run_id: str,
        task_id: str,
        trajectory: Trajectory,
        success: bool,
        final_response: str | None,
        total_execution_time_ms: float,
        error: str | None
) -> RunResult:

        run_result = RunResult(
            run_id=run_id,
            task_id=task_id,
            trajectory=trajectory,
            success=success,
            final_response=final_response,
            total_execution_time_ms=total_execution_time_ms,
            error=error
        )

        return run_result

    def run_task(self, task_id: str, user_input: str) -> RunResult:

    # 1. Generate a unique ID for this execution
        run_id = str(uuid4())

        # 2. Record when the execution starts
        started_at = datetime.now(timezone.utc)
        start_time = time.perf_counter()

        # 3. Create a fresh logger for this run
        logger = TrajectoryLogger()

        # 4. Initialize default values
        success = False
        error = None
        final_response = None

        try:
            # 5. Prepare the input for LangGraph
            state = {
                "messages": [("user", user_input)]
            }

            # 6. Execute the shopping agent and attach the logger
            response = self.agent.invoke(
                state,
                config={"callbacks": [logger]}
            )

            # 7. Extract the final response
            final_response = response["messages"][-1].content

            # 8. Mark execution as successful
            success = True

        except Exception as e:
            # 9. Capture execution errors
            error = str(e)
            success = False

        finally:
            # 10. Record completion information
            completed_at = datetime.now(timezone.utc)

            execution_time_ms = (
                time.perf_counter() - start_time
            ) * 1000

        # 11. Retrieve all tool execution records
        tool_calls = logger.get_tool_calls()

        # 12. Create the trajectory
        trajectory = self.create_trajectory(
            run_id=run_id,
            task_id=task_id,
            tool_calls=tool_calls,
            started_at=started_at,
            completed_at=completed_at,
            final_response=final_response
        )

        # 13. Create the overall run result
        run_result = self.create_run_result(
            run_id=run_id,
            task_id=task_id,
            trajectory=trajectory,
            success=success,
            final_response=final_response,
            total_execution_time_ms=execution_time_ms,
            error=error
        )

        # 14. Return the result
        return run_result

    def evaluate_run(self, run_result: RunResult) -> EvaluationResult:
        """
        Evaluate the run result using the evaluate_run_metrics function.

        Args:
            run_result (RunResult): The result of the run to be evaluated.

        Returns:
            dict: A dictionary containing evaluation metrics.
        """
        return evaluate_run_metrics(run_result)

    def evaluate_trajectory(self, run_result: RunResult, user_request: str | None = None,
                            use_llm: bool = False):
        """Return detailed rule-based trajectory quality, optionally enriched by a judge."""
        evaluation = self.trajectory_evaluator.evaluate(run_result, user_request)
        if use_llm:
            if self.llm_judge is None:
                evaluation.llm_error = "LLM judge was requested but is not configured."
            elif user_request is None:
                evaluation.llm_error = "LLM judge requires the original user request."
            else:
                try:
                    evaluation.llm_judgment = self.llm_judge.evaluate(run_result, user_request).model_dump(mode="json")
                except Exception as exc:
                    evaluation.llm_error = f"LLM judge failed: {exc}"
        return evaluation

    def evaluation_report(self, run_result: RunResult, user_request: str | None = None,
                          use_llm: bool = False) -> dict:
        evaluation = self.evaluate_trajectory(run_result, user_request, use_llm)
        return build_evaluation_report(run_result, evaluation)
