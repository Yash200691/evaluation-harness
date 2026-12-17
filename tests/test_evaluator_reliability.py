"""Behavior and edge-case coverage for the rule-based evaluator."""

from datetime import datetime, timezone
from unittest.mock import Mock
from unittest.mock import patch

import pytest

from src.agent_eval.evaluation.comparison import ComparisonWeights, compare_trajectories
from src.agent_eval.evaluation.llm_judge import LLMTrajectoryJudge
from src.agent_eval.evaluation.report import build_evaluation_report, save_evaluation_report
from src.agent_eval.evaluation.trajectory_evaluator import TrajectoryEvaluator
from src.agent_eval.models.run_result import RunResult
from src.agent_eval.models.tool_call import ToolCallRecord
from src.agent_eval.models.trajectory import Trajectory
from src.agent_eval.models.trajectory_evaluation import DimensionScore, LLMJudgeResult, TrajectoryEvaluation
from src.agent_eval.runner.run_manager import RunManager


def make_call(name, args=None, result=None, status="success", sequence=None, **extra):
    return ToolCallRecord(
        tool_name=name,
        arguments=args or {},
        result=result,
        status=status,
        sequence_id=sequence,
        **extra,
    )


def make_run(calls, *, run_id="run", success=True):
    now = datetime.now(timezone.utc)
    trajectory = Trajectory(
        run_id=run_id,
        task_id="same-task",
        tool_calls=calls,
        started_at=now,
        completed_at=now,
        final_response="done" if success else None,
    )
    return RunResult(
        run_id=run_id,
        task_id="same-task",
        trajectory=trajectory,
        success=success,
        total_execution_time_ms=12.0,
    )


def make_evaluation(run_id, *, quality=None, redundancy=None):
    dims = {
        name: DimensionScore(score=quality if name == "tool_selection" else None, explanation="fixture")
        for name in (
            "tool_selection", "argument_correctness", "execution_order",
            "tool_effectiveness", "redundancy", "error_recovery",
        )
    }
    dims["redundancy"] = DimensionScore(score=redundancy, explanation="fixture")
    return TrajectoryEvaluation(
        run_id=run_id,
        task_id="same-task",
        **dims,
    )


def test_correct_and_incorrect_tool_selection():
    evaluator = TrajectoryEvaluator()
    correct = evaluator.evaluate(make_run([
        make_call("search_products", result={"products": []})
    ]))
    incorrect = evaluator.evaluate(make_run([
        make_call("pay_by_magic", result={"success": True})
    ], run_id="bad"))
    unrelated = evaluator.evaluate(make_run([
        make_call("search_products", {}, {"products": [{"product_id": "known"}]}),
        make_call("get_product_details", {"product_id": "unrelated"}, {"product": {"product_id": "unrelated"}}),
    ], run_id="unrelated"))
    assert correct.tool_selection.score == 1
    assert incorrect.tool_selection.score == 0
    assert "Unknown or unsupported tool" in incorrect.tool_selection.issues[0]
    assert unrelated.tool_selection.score == 1
    assert unrelated.argument_correctness.score < 1


def test_invalid_arguments_include_boolean_quantity_and_invalid_search_ranges():
    evaluator = TrajectoryEvaluator()
    result = evaluator.evaluate(make_run([
        make_call("add_to_cart", {"product_id": "p1", "quantity": True}, {"success": True}),
        make_call("search_products", {"max_price": None, "min_ram": "sixteen"}, {"products": []}),
        make_call("search_products", {"max_price": -1, "min_ram": 0}, {"products": []}),
    ]), "Find a laptop under 60000 with 16 GB RAM")
    assert result.argument_correctness.score is not None
    assert result.argument_correctness.score < 1


def test_tool_message_wrapped_json_is_used_for_effectiveness():
    result = TrajectoryEvaluator().evaluate(make_run([
        make_call("search_products", {"category": "laptop"}, {
            "content": "{\"products\": [{\"product_id\": \"p1\"}]}",
            "type": "tool", "status": "success",
        })
    ]))
    assert result.tool_effectiveness.score == 1


def test_argument_evaluator_rejects_product_not_in_prior_search_results():
    result = TrajectoryEvaluator().evaluate(make_run([
        make_call("search_products", {}, {"products": [{"product_id": "known"}]}),
        make_call("add_to_cart", {"product_id": "other", "quantity": 1}, {"success": True}),
    ]))
    assert result.argument_correctness.score < 1


def test_argument_evaluator_uses_not_found_observation_to_reject_product_id():
    result = TrajectoryEvaluator().evaluate(make_run([
        make_call("get_product_details", {"product_id": "missing"}, {"error": "Product not found"})
    ]))
    assert result.argument_correctness.score < 1


def test_alternative_valid_order_and_required_dependency_order():
    evaluator = TrajectoryEvaluator()
    valid = evaluator.evaluate(make_run([
        make_call("get_product_details", {"product_id": "p1"}, {"product": {"product_id": "p1"}}, sequence=0),
        make_call("search_products", {}, {"products": [{"product_id": "p1"}]}, sequence=1),
        make_call("add_to_cart", {"product_id": "p1", "quantity": 1}, {"success": True}, sequence=2),
        make_call("checkout", {}, {"success": True}, sequence=3),
    ]))
    invalid = evaluator.evaluate(make_run([
        make_call("checkout", {}, {"success": False}, sequence=0),
        make_call("add_to_cart", {"product_id": "p1", "quantity": 1}, {"success": True}, sequence=1),
    ], run_id="invalid-order"))
    assert valid.execution_order.score == 1
    assert invalid.execution_order.score == 0


def test_single_checkout_has_indeterminate_order_without_cart_history():
    evaluated = TrajectoryEvaluator().evaluate(make_run([
        make_call("checkout", {}, {"success": False})
    ]))
    assert evaluated.tool_selection.score == 1
    assert evaluated.execution_order.score is None


def test_unnecessary_repeat_is_penalized_but_justified_repeats_are_not():
    evaluator = TrajectoryEvaluator()
    unnecessary = evaluator.evaluate(make_run([
        make_call("search_products", {"category": "laptop"}, {"products": [{"product_id": "p1"}]}),
        make_call("search_products", {"category": "laptop"}, {"products": [{"product_id": "p1"}]}),
    ]))
    justified_empty_retry = evaluator.evaluate(make_run([
        make_call("search_products", {"category": "laptop"}, {"products": []}),
        make_call("search_products", {"category": "laptop"}, {"products": [{"product_id": "p1"}]}),
    ], run_id="retry"))
    justified_cart_repeat = evaluator.evaluate(make_run([
        make_call("add_to_cart", {"product_id": "p1", "quantity": 1}, {"success": True}),
        make_call("add_to_cart", {"product_id": "p1", "quantity": 1}, {"success": True}),
    ], run_id="cart-repeat"))
    assert unnecessary.redundancy.score == 0.5
    assert justified_empty_retry.redundancy.score == 1
    assert justified_cart_repeat.redundancy.score == 1


def test_error_recovery_success_and_failure():
    evaluator = TrajectoryEvaluator()
    recovered = evaluator.evaluate(make_run([
        make_call("add_to_cart", {"product_id": "p1", "quantity": 10}, {"success": False}),
        make_call("add_to_cart", {"product_id": "p1", "quantity": 1}, {"success": True}),
    ]))
    failed = evaluator.evaluate(make_run([
        make_call("get_product_details", {"product_id": "missing"}, {"error": "not found"}),
        make_call("get_product_details", {"product_id": "missing"}, {"error": "not found"}),
    ], run_id="failed-recovery"))
    assert recovered.error_recovery.score == 1
    assert failed.error_recovery.score == 0


def test_successful_identical_retry_after_transient_failure_counts_as_recovery():
    result = TrajectoryEvaluator().evaluate(make_run([
        make_call("search_products", {"category": "laptop"}, None, status="failure"),
        make_call("search_products", {"category": "laptop"}, {"products": [{"product_id": "p1"}]}),
    ]))
    assert result.error_recovery.score == 1


def test_empty_and_incomplete_trajectories_preserve_unavailable_scores():
    evaluator = TrajectoryEvaluator()
    empty = evaluator.evaluate(make_run([]))
    incomplete = evaluator.evaluate(make_run([
        make_call("search_products", {"category": "laptop"}, None, started_at=None, completed_at=None)
    ], run_id="incomplete"))
    assert empty.overall_trajectory_score is None
    assert empty.tool_effectiveness.score is None
    assert incomplete.tool_effectiveness.score is None
    assert incomplete.tool_selection.score == 1
    assert incomplete.overall_trajectory_score is not None


def test_overall_score_weights_are_configurable_and_ignore_unavailable_dimensions():
    sample_run = make_run([
        make_call("search_products", {"category": "laptop", "max_price": 70000}, {"products": [{"product_id": "p1"}]})
    ])
    equal = TrajectoryEvaluator().evaluate(sample_run, "Find a laptop under 60000")
    argument_weighted = TrajectoryEvaluator({"argument_correctness": 3}).evaluate(
        sample_run, "Find a laptop under 60000"
    )
    assert equal.execution_order.score is None
    assert argument_weighted.overall_trajectory_score < equal.overall_trajectory_score
    assert argument_weighted.overall_score_weights["argument_correctness"] == 3

    zero_weights = TrajectoryEvaluator({name: 0 for name in (
        "tool_selection", "argument_correctness", "execution_order",
        "tool_effectiveness", "redundancy", "error_recovery",
    )}).evaluate(sample_run)
    assert zero_weights.overall_trajectory_score is None


def test_tool_call_record_rejects_unrecognized_status():
    with pytest.raises(ValueError):
        make_call("search_products", status="unknown")


def test_comparison_does_not_penalize_necessary_call_volume():
    evaluation_a = make_evaluation("a", quality=1, redundancy=1)
    evaluation_b = make_evaluation("b", quality=1, redundancy=1)
    comparison = compare_trajectories(
        [evaluation_a, evaluation_b],
        tool_call_counts={"a": 2, "b": 5},
        task_success={"a": True, "b": True},
    )
    assert comparison.tool_call_counts == {"a": 2, "b": 5}
    assert comparison.composite_scores["a"] == comparison.composite_scores["b"]
    assert comparison.winner_run_id is None  # Different counts alone do not select a winner.


def test_comparison_configurable_weights_change_the_winner():
    high_quality = make_evaluation("quality", quality=1, redundancy=1)
    low_quality = make_evaluation("success", quality=0, redundancy=1)
    by_quality = compare_trajectories(
        [high_quality, low_quality],
        task_success={"quality": False, "success": True},
        weights=ComparisonWeights(dimension_scores=1, execution_time=0, call_efficiency=0, task_success=0),
    )
    by_success = compare_trajectories(
        [high_quality, low_quality],
        task_success={"quality": False, "success": True},
        weights=ComparisonWeights(dimension_scores=0, execution_time=0, call_efficiency=0, task_success=1),
    )
    assert by_quality.winner_run_id == "quality"
    assert by_success.winner_run_id == "success"


def test_comparison_omits_missing_dimensions_instead_of_filling_them():
    evidence = make_evaluation("evidence", quality=0.8, redundancy=None)
    missing = make_evaluation("missing", quality=None, redundancy=None)
    comparison = compare_trajectories(
        [evidence, missing],
        weights=ComparisonWeights(dimension_scores=1, execution_time=0, call_efficiency=0, task_success=0),
    )
    assert comparison.component_scores["evidence"]["trajectory_quality"] == 0.8
    assert comparison.component_scores["missing"]["trajectory_quality"] is None
    assert comparison.composite_scores["evidence"] == 0.8
    assert comparison.composite_scores["missing"] is None
    assert comparison.winner_run_id == "evidence"


def test_llm_judge_and_run_manager_fall_back_to_rule_based_result_on_failure():
    failing_model = Mock()
    failing_model.invoke.side_effect = RuntimeError("temporary API failure")
    manager = RunManager(agent=Mock(), llm_judge=LLMTrajectoryJudge(failing_model))
    result = manager.evaluate_trajectory(
        make_run([make_call("search_products", {}, {"products": [{"product_id": "p1"}]})]),
        "Find a laptop",
        use_llm=True,
    )
    assert result.llm_judgment is None
    assert "temporary API failure" in result.llm_error
    assert result.tool_selection.score == 1  # Rule-based scores remain available.


def test_llm_judge_rejects_invalid_structured_schema():
    model = Mock()
    model.invoke.return_value = {"findings": []}  # summary is required
    with pytest.raises(ValueError):
        LLMTrajectoryJudge(model).evaluate(make_run([]), "Find a laptop")


def test_live_judge_factory_requests_pydantic_structured_output():
    model = Mock()
    structured_model = Mock()
    model.with_structured_output.return_value = structured_model
    with patch("src.agent_eval.agent.llm.create_llm", return_value=model):
        judge = LLMTrajectoryJudge.from_groq_environment()
    model.with_structured_output.assert_called_once_with(LLMJudgeResult)
    assert judge.model is structured_model


def test_judge_requested_without_configuration_reports_fallback():
    manager = RunManager(agent=Mock())
    evaluation = manager.evaluate_trajectory(
        make_run([make_call("search_products", {}, {"products": [{"product_id": "p1"}]})]),
        "Find a laptop",
        use_llm=True,
    )
    assert evaluation.llm_judgment is None
    assert "not configured" in evaluation.llm_error
    assert evaluation.tool_selection.score == 1


def test_json_report_can_be_saved_and_keeps_task_success_separate(tmp_path):
    run_result = make_run([
        make_call("search_products", {}, {"products": [{"product_id": "p1"}]})
    ], success=False)
    evaluation = TrajectoryEvaluator().evaluate(run_result)
    report = build_evaluation_report(run_result, evaluation)
    destination = save_evaluation_report(report, tmp_path / "nested" / "report.json")
    assert destination.exists()
    assert '"task_success": false' in destination.read_text(encoding="utf-8")
    assert report["successful_tool_calls"] == 1
    assert report["task_success"] is False
