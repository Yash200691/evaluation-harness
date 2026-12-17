"""Assesses evidence that an agent adapted after tool failures."""

from src.agent_eval.models.trajectory_evaluation import DimensionScore
from src.agent_eval.evaluation.rules_common import call_succeeded
from src.agent_eval.evaluation.tool_registry import SHOPPING_TOOL_REGISTRY, ToolRegistry, call_result_succeeded


class ErrorRecoveryEvaluator:
    def __init__(self, registry: ToolRegistry | None = None):
        self.registry = registry or SHOPPING_TOOL_REGISTRY

    def evaluate(self, calls: list) -> DimensionScore:
        opportunities, recovered, issues = 0, 0, []
        for index, call in enumerate(calls):
            spec = self.registry.get(call.tool_name)
            outcome = call_result_succeeded(call, spec) if self.registry is not SHOPPING_TOOL_REGISTRY else call_succeeded(call)
            if outcome is None or outcome:
                continue
            later = calls[index + 1:]
            same_tool = next((item for item in later if item.tool_name == call.tool_name), None)
            if same_tool is not None:
                opportunities += 1
                if call_succeeded(same_tool):
                    recovered += 1
                elif same_tool.arguments == call.arguments:
                    issues.append(f"Repeated failed {call.tool_name} with unchanged arguments.")
            elif call.tool_name in self.registry.names:
                opportunities += 1
                if any(call_succeeded(item) for item in later):
                    recovered += 1
        if opportunities == 0:
            return DimensionScore(score=None, explanation="No failure recovery opportunity was observed.")
        return DimensionScore(score=recovered / opportunities, explanation="Measures changed successful retries or subsequent progress after failures.", issues=issues)
