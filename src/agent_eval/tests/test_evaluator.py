
import pytest
from datetime import datetime, timezone

from src.agent_eval.models.tool_call import ToolCallRecord
from src.agent_eval.models.trajectory import Trajectory
from src.agent_eval.models.run_result import RunResult
from src.agent_eval.evaluation.evaluation import calculate_tool_metrics
from src.agent_eval.evaluation.evaluate_run import evaluate_run

# --------------------------------------------------
# Helper Functions
# --------------------------------------------------

def create_tool_call(tool_name: str, status: str) -> ToolCallRecord:
    """Create a sample tool execution record."""

    return ToolCallRecord(
        tool_name=tool_name,
        arguments={},
        result={"message": "Operation completed"} if status == "success" else None,
        status=status,
        error=None if status == "success" else "Tool execution failed"
    )


def create_run(tool_calls: list, success: bool) -> RunResult:
    """Create a sample RunResult for testing."""

    now = datetime.now(timezone.utc)

    trajectory = Trajectory(
        run_id="run_001",
        task_id="task_001",
        tool_calls=tool_calls,
        started_at=now,
        completed_at=now,
        final_response="Task completed" if success else "Task failed"
    )

    return RunResult(
        run_id="run_001",
        task_id="task_001",
        trajectory=trajectory,
        success=success,
        final_response="Task completed" if success else "Task failed",
        total_execution_time_ms=2500.0,
        error=None if success else "Task execution failed"
    )


# --------------------------------------------------
# Test 1: All Tool Calls Successful
# --------------------------------------------------

def test_all_tool_calls_successful():

    tool_calls = [
        create_tool_call("search_products", "success"),
        create_tool_call("get_product_details", "success"),
        create_tool_call("add_to_cart", "success")
    ]

    run = create_run(tool_calls, success=True)

    result = evaluate_run(run)

    assert result.tool_call_count == 3
    assert result.successful_tool_calls == 3
    assert result.failed_tool_calls == 0
    assert result.tool_efficiency == 1.0
    assert result.task_success is True


# --------------------------------------------------
# Test 2: Some Tool Calls Failed
# --------------------------------------------------

def test_some_tool_calls_failed():

    tool_calls = [
        create_tool_call("search_products", "success"),
        create_tool_call("get_product_details", "failure"),
        create_tool_call("add_to_cart", "success")
    ]

    run = create_run(tool_calls, success=True)

    result = evaluate_run(run)

    assert result.tool_call_count == 3
    assert result.successful_tool_calls == 2
    assert result.failed_tool_calls == 1
    assert result.tool_efficiency == pytest.approx(2 / 3)
    assert result.task_success is True


# --------------------------------------------------
# Test 3: No Tool Calls, Task Successful
# --------------------------------------------------

def test_no_tool_calls_task_successful():

    tool_calls = []

    run = create_run(tool_calls, success=True)

    result = evaluate_run(run)

    assert result.tool_call_count == 0
    assert result.successful_tool_calls == 0
    assert result.failed_tool_calls == 0
    assert result.tool_efficiency == 1.0
    assert result.task_success is True


# --------------------------------------------------
# Test 4: No Tool Calls, Task Failed
# --------------------------------------------------

def test_no_tool_calls_task_failed():

    tool_calls = []

    run = create_run(tool_calls, success=False)

    result = evaluate_run(run)

    assert result.tool_call_count == 0
    assert result.successful_tool_calls == 0
    assert result.failed_tool_calls == 0
    assert result.tool_efficiency == 0.0
    assert result.task_success is False
    assert result.failure_reason == "Task execution failed"


# --------------------------------------------------
# Test 5: Task Failed Despite Successful Tool Calls
# --------------------------------------------------

def test_task_failure_despite_successful_tools():

    tool_calls = [
        create_tool_call("search_products", "success"),
        create_tool_call("get_product_details", "success")
    ]

    run = create_run(tool_calls, success=False)

    result = evaluate_run(run)

    assert result.tool_call_count == 2
    assert result.successful_tool_calls == 2
    assert result.failed_tool_calls == 0
    assert result.tool_efficiency == 1.0

    # Tool execution succeeded, but the overall task failed.
    assert result.task_success is False
    assert result.failure_reason == "Task execution failed"


# --------------------------------------------------
# Test 6: Direct Tool Metrics Test
# --------------------------------------------------

def test_calculate_tool_metrics():

    tool_calls = [
        create_tool_call("search_products", "success"),
        create_tool_call("get_product_details", "success"),
        create_tool_call("add_to_cart", "failure"),
        create_tool_call("checkout", "success")
    ]

    metrics = calculate_tool_metrics(
        tool_calls,
        task_success=True
    )

    assert metrics["tool_call_count"] == 4
    assert metrics["successful_tool_calls"] == 3
    assert metrics["failed_tool_calls"] == 1
    assert metrics["tool_efficiency"] == pytest.approx(0.75)