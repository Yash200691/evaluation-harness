from src.agent_eval.evaluation.evaluation import calculate_tool_metrics
from src.agent_eval.models.run_result import RunResult
from src.agent_eval.models.evaluation_result import EvaluationResult
def evaluate_run(run: RunResult):
    """
    Evaluate a run and calculate metrics based on the trajectory of tool calls.

    Args:
        run (RunResult): The run result to evaluate.
    """

    tool_metrics=calculate_tool_metrics(run.trajectory.tool_calls,run.success)

    evaluation_result=EvaluationResult(
        run_id=run.run_id,
        task_id=run.task_id,
        tool_call_count=tool_metrics["tool_call_count"],
        successful_tool_calls=tool_metrics["successful_tool_calls"],
        failed_tool_calls=tool_metrics["failed_tool_calls"],
        tool_efficiency=tool_metrics["tool_efficiency"],
        execution_time_ms=run.total_execution_time_ms,
        task_success=run.success,
        failure_reason=run.error
    )
    return evaluation_result