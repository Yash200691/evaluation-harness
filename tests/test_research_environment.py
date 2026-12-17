"""Coverage of generic registry evaluation and the second local environment."""

from datetime import datetime, timezone

from src.agent_eval.environment.research_demo import evaluate_research_demo
from src.agent_eval.environment.research_environment import DocumentResearchEnvironment, RESEARCH_TOOL_REGISTRY
from src.agent_eval.evaluation.trajectory_evaluator import TrajectoryEvaluator
from src.agent_eval.evaluation.tool_registry import ToolArgumentSpec, ToolRegistry, ToolSpec
from src.agent_eval.models.run_result import RunResult
from src.agent_eval.models.tool_call import ToolCallRecord
from src.agent_eval.models.trajectory import Trajectory


def make_run(calls):
    now = datetime.now(timezone.utc)
    trajectory = Trajectory(run_id="research-test", task_id="research", started_at=now, tool_calls=calls)
    return RunResult(run_id="research-test", task_id="research", trajectory=trajectory, success=True, total_execution_time_ms=1)


def call(name, args, result, sequence, status="success"):
    return ToolCallRecord(tool_name=name, arguments=args, result=result, status=status, sequence_id=sequence)


def test_research_demo_uses_shared_evaluator_across_environment():
    run, evaluation = evaluate_research_demo()
    assert run.success
    assert [item.tool_name for item in run.trajectory.tool_calls] == [
        "search_documents", "read_document", "extract_information", "summarize_document"
    ]
    assert evaluation.tool_selection.score == 1
    assert evaluation.argument_correctness.score == 1
    assert evaluation.execution_order.score == 1
    assert evaluation.tool_effectiveness.score == 1
    assert evaluation.overall_trajectory_score == 1


def test_research_dependency_order_is_checked_but_independent_searches_are_allowed():
    calls = [
        call("read_document", {"document_id": "doc_solar"}, {"document": {"content": "42 GWh"}}, 0),
        call("search_documents", {"query": "solar"}, {"documents": [{"document_id": "doc_solar"}]}, 1),
        call("extract_information", {"document_id": "doc_solar", "question": "generation?"}, {"evidence": "42 GWh"}, 2),
    ]
    order = TrajectoryEvaluator(registry=RESEARCH_TOOL_REGISTRY).evaluate(make_run(calls)).execution_order
    assert order.score == 0.5
    assert "read_document occurred before successful search_documents" in order.issues


def test_registry_checks_required_types_and_unknown_tools():
    registry = ToolRegistry(tools=[ToolSpec(
        name="lookup", description="Lookup", arguments={
            "key": ToolArgumentSpec(value_type="string", required=True),
            "limit": ToolArgumentSpec(value_type="integer", minimum=1),
        }, useful_result_path="items", useful_result_kind="nonempty_collection",
    )])
    calls = [
        call("lookup", {"key": "x", "limit": True}, {"items": [1]}, 0),
        call("not_registered", {}, {}, 1),
    ]
    evaluated = TrajectoryEvaluator(registry=registry).evaluate(make_run(calls))
    assert evaluated.argument_correctness.score == 0.5
    assert evaluated.tool_selection.score == 0.5


def test_research_tools_return_error_records_for_missing_docs_and_bad_arguments():
    env = DocumentResearchEnvironment()
    assert "error" in env.execute("read_document", {"document_id": "missing"})
    assert "error" in env.execute("read_document", {})
    assert "error" in env.execute("web_search", {"query": "solar"})
