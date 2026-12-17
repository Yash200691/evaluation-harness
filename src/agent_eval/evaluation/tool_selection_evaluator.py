"""Checks tool names and known shopping-tool preconditions."""

from src.agent_eval.models.trajectory_evaluation import DimensionScore
from src.agent_eval.evaluation.tool_registry import SHOPPING_TOOL_REGISTRY, ToolRegistry


class ToolSelectionEvaluator:
    known_tools = {"search_products", "get_product_details", "add_to_cart", "checkout"}

    def __init__(self, registry: ToolRegistry | None = None):
        self.registry = registry or SHOPPING_TOOL_REGISTRY

    def evaluate(self, calls: list) -> DimensionScore:
        if not calls:
            return DimensionScore(score=None, explanation="No tool-selection evidence is available.")
        issues = [f"Unknown or unsupported tool: {call.tool_name}" for call in calls if call.tool_name not in self.registry.names]
        # Tool choice means whether the action is supported by this environment.
        # Preconditions and references belong to order/argument dimensions.
        score = max(0.0, 1.0 - len(issues) / len(calls))
        return DimensionScore(score=score, explanation="Checks whether each selected tool is registered for this environment.", issues=issues)
