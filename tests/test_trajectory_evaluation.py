from datetime import datetime, timezone
from unittest.mock import Mock
from uuid import uuid4

import pytest

from src.agent_eval.evaluation.comparison import compare_trajectories
from src.agent_eval.evaluation.llm_judge import LLMTrajectoryJudge
from src.agent_eval.evaluation.report import build_evaluation_report
from src.agent_eval.evaluation.report import save_evaluation_report
from src.agent_eval.evaluation.trajectory_evaluator import TrajectoryEvaluator
from src.agent_eval.models.run_result import RunResult
from src.agent_eval.models.tool_call import ToolCallRecord
from src.agent_eval.models.trajectory import Trajectory
from src.agent_eval.models.trajectory_evaluation import LLMJudgeResult
from src.agent_eval.logger.trajectory_logger import TrajectoryLogger
from src.agent_eval.runner.run_manager import RunManager


def call(name, args=None, result=None, status="success", seq=None):
    return ToolCallRecord(tool_name=name, arguments=args or {}, result=result, status=status,
                          error="failed" if status == "failure" else None, sequence_id=seq)


def run(calls, success=True, run_id="r1"):
    now = datetime.now(timezone.utc)
    trajectory = Trajectory(run_id=run_id, task_id="task", tool_calls=calls,
                            started_at=now, completed_at=now, final_response="done" if success else None)
    return RunResult(run_id=run_id, task_id="task", trajectory=trajectory, success=success,
                     final_response=trajectory.final_response, total_execution_time_ms=100, error=None)


def test_good_shopping_trajectory_and_report():
    result = run([
        call("search_products", {"category": "laptop", "max_price": 60000}, {"products": [{"product_id": "p1"}]}, seq=0),
        call("add_to_cart", {"product_id": "p1", "quantity": 1}, {"success": True}, seq=1),
        call("checkout", {}, {"success": True}, seq=2),
    ])
    evaluated = TrajectoryEvaluator().evaluate(result, "Buy a laptop under 60000")
    assert evaluated.tool_selection.score == 1
    assert evaluated.argument_correctness.score == 1
    assert evaluated.execution_order.score == 1
    assert evaluated.overall_trajectory_score == 1
    report = build_evaluation_report(result, evaluated)
    assert report["total_tool_calls"] == 3


def test_inappropriate_checkout_and_order():
    evaluated = TrajectoryEvaluator().evaluate(run([call("checkout", {}, {"success": False})]))
    assert evaluated.tool_selection.score == 1
    assert evaluated.execution_order.score is None


def test_invalid_arguments_and_failed_effectiveness():
    result = run([call("add_to_cart", {"product_id": "", "quantity": 0}, {"success": False}, "success")])
    evaluated = TrajectoryEvaluator().evaluate(result)
    assert evaluated.argument_correctness.score == 0
    assert evaluated.tool_effectiveness.score == 0


def test_duplicate_action_penalized_but_repeat_context_reported():
    calls = [call("search_products", {"category": "laptop"}, {"products": [{"product_id": "x"}]}, seq=0),
             call("search_products", {"category": "laptop"}, {"products": [{"product_id": "x"}]}, seq=1)]
    evaluated = TrajectoryEvaluator().evaluate(run(calls))
    assert evaluated.redundancy.score == 0.5
    assert "followed a useful result" in evaluated.redundancy.issues[0]


def test_failed_call_then_changed_success_is_recovery():
    evaluated = TrajectoryEvaluator().evaluate(run([
        call("add_to_cart", {"product_id": "p", "quantity": 10}, {"success": False}, "success", 0),
        call("add_to_cart", {"product_id": "p", "quantity": 1}, {"success": True}, "success", 1),
    ]))
    assert evaluated.error_recovery.score == 1


def test_identical_failed_retry_is_not_recovery():
    evaluated = TrajectoryEvaluator().evaluate(run([
        call("get_product_details", {"product_id": "missing"}, {"error": "not found"}, "success", 0),
        call("get_product_details", {"product_id": "missing"}, {"error": "not found"}, "success", 1),
    ]))
    assert evaluated.error_recovery.score == 0
    assert evaluated.redundancy.score == 1


def test_insufficient_evidence_is_unavailable():
    evaluated = TrajectoryEvaluator().evaluate(run([]))
    assert evaluated.argument_correctness.score is None
    assert evaluated.overall_trajectory_score is None


def test_comparison_considers_quality_and_not_only_call_count():
    evaluator = TrajectoryEvaluator()
    a = evaluator.evaluate(run([call("search_products", {}, {"products": []})], run_id="a"))
    b = evaluator.evaluate(run([call("search_products", {}, {"products": [{"id": "p"}]})], run_id="b"))
    comparison = compare_trajectories([a, b], tool_call_counts={"a": 1, "b": 3}, task_success={"a": True, "b": True})
    assert comparison.ranking[0] == "b"
    assert set(comparison.component_scores["b"]) == {"trajectory_quality", "execution_time", "call_efficiency", "task_success"}
    assert comparison.composite_scores["b"] > comparison.composite_scores["a"]


def test_logger_preserves_invocation_order_when_completion_order_differs():
    logger = TrajectoryLogger()
    earlier, later = uuid4(), uuid4()
    logger.on_tool_start({"name": "search_products"}, '{"category":"laptop"}', run_id=earlier)
    logger.on_tool_start({"name": "get_product_details"}, '{"product_id":"p1"}', run_id=later)
    logger.on_tool_end({"product": {"product_id": "p1"}}, run_id=later)
    logger.on_tool_end({"products": []}, run_id=earlier)
    assert [record.tool_name for record in logger.get_tool_calls()] == ["search_products", "get_product_details"]
    assert [record.sequence_id for record in logger.get_tool_calls()] == [0, 1]


def test_logger_parses_python_style_tool_argument_mapping():
    logger = TrajectoryLogger()
    call_id = uuid4()
    logger.on_tool_start(
        {"name": "search_products"},
        "{'category': 'laptop', 'max_price': 60000, 'min_ram': 16}",
        run_id=call_id,
    )
    logger.on_tool_end({"products": []}, run_id=call_id)
    assert logger.get_tool_calls()[0].arguments == {
        "category": "laptop", "max_price": 60000, "min_ram": 16
    }


def test_run_manager_import_has_valid_optional_judge_type():
    assert RunManager is not None


def test_llm_invalid_json_and_api_failure_are_observable():
    model = Mock()
    model.invoke.return_value.content = "not json"
    with pytest.raises(Exception):
        LLMTrajectoryJudge(model).evaluate(run([]), "Find something")
    model.invoke.side_effect = RuntimeError("network")
    with pytest.raises(RuntimeError):
        LLMTrajectoryJudge(model).evaluate(run([]), "Find something")


def test_llm_judge_accepts_structured_model_output():
    model = Mock()
    expected = LLMJudgeResult(findings=[], summary="The observed path is sensible.")
    model.invoke.return_value = expected
    assert LLMTrajectoryJudge(model).evaluate(run([]), "Find something") == expected
