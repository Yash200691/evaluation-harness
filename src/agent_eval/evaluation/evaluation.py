from src.agent_eval.models.tool_call import ToolCallRecord
def calculate_tool_metrics(trajectory:list[ToolCallRecord],task_success):
    """
    Calculate metrics for a list of tool call records.

    Returns:
        dict: A dictionary containing the calculated metrics.
    """
    total_tool_calls=len(trajectory)
    successful_tool_calls=sum(1 for record in trajectory if record.status=="success")
    failed_tool_calls=sum(1 for record in trajectory if record.status=="failure")
    success_rate = (
    successful_tool_calls / total_tool_calls
    if total_tool_calls > 0
    else (1.0 if task_success else 0.0)
)

    return {
    "tool_call_count": total_tool_calls,
    "successful_tool_calls": successful_tool_calls,
    "failed_tool_calls": failed_tool_calls,
    "tool_efficiency": success_rate
}
