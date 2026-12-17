"""Checks only dependency order that the environment can verify."""

from src.agent_eval.models.trajectory_evaluation import DimensionScore
from src.agent_eval.evaluation.rules_common import call_succeeded, result_dict
from src.agent_eval.evaluation.tool_registry import SHOPPING_TOOL_REGISTRY, ToolRegistry, call_result_succeeded


class ExecutionOrderEvaluator:
    def __init__(self, registry: ToolRegistry | None = None):
        self.registry = registry or SHOPPING_TOOL_REGISTRY

    def evaluate(self, calls: list) -> DimensionScore:
        if not calls:
            return DimensionScore(score=None, explanation="No execution-order evidence is available.")
        if self.registry is not SHOPPING_TOOL_REGISTRY:
            issues = []
            checks = []
            successful_tools: set[str] = set()
            known = self.registry.names
            for call in calls:
                spec = self.registry.get(call.tool_name)
                if spec is None:
                    continue
                for dependency in spec.dependencies:
                    if dependency in known:
                        checks.append(dependency in successful_tools)
                        if dependency not in successful_tools:
                            issues.append(f"{call.tool_name} occurred before successful {dependency}")
                if call_result_succeeded(call, spec):
                    successful_tools.add(call.tool_name)
            if not checks:
                return DimensionScore(score=None, explanation="No registered tool dependency was observed to assess ordering.")
            return DimensionScore(score=sum(checks) / len(checks), explanation="Checks declared tool dependencies against earlier successful calls.", issues=issues)
        checks, issues, cart_populated = [], [], False
        checkout_seen = False
        has_cart_addition_call = any(call.tool_name == "add_to_cart" for call in calls)
        for call in calls:
            if call.tool_name == "checkout":
                checkout_seen = True
                if has_cart_addition_call:
                    checks.append(cart_populated)
                    if not cart_populated:
                        issues.append("checkout occurred before a successful cart addition")
            if call.tool_name == "add_to_cart" and call_succeeded(call) and result_dict(call.result).get("success") is True:
                cart_populated = True
        if not checkout_seen or not checks:
            return DimensionScore(score=None, explanation="No checkout dependency was observed to assess ordering.")
        score = sum(checks) / len(checks)
        return DimensionScore(score=score, explanation="Checks the required successful cart-addition before checkout dependency; other sequences remain flexible.", issues=issues)
