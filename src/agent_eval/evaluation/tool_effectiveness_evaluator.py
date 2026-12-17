"""Measures observable success and whether calls returned usable results."""

from src.agent_eval.models.trajectory_evaluation import DimensionScore
from src.agent_eval.evaluation.rules_common import result_dict
from src.agent_eval.evaluation.tool_registry import SHOPPING_TOOL_REGISTRY, ToolRegistry, call_result_succeeded, result_path_values


class ToolEffectivenessEvaluator:
    def __init__(self, registry: ToolRegistry | None = None):
        self.registry = registry or SHOPPING_TOOL_REGISTRY

    def evaluate(self, calls: list) -> DimensionScore:
        if not calls:
            return DimensionScore(score=None, explanation="No tool calls are available to assess effectiveness.")
        useful: list[bool] = []
        for call in calls:
            if self.registry is not SHOPPING_TOOL_REGISTRY:
                spec = self.registry.get(call.tool_name)
                if spec is None:
                    continue
                succeeded = call_result_succeeded(call, spec)
                if succeeded is False:
                    useful.append(False)
                elif succeeded is True and spec.useful_result_path:
                    values = result_path_values(result_dict(call.result), spec.useful_result_path)
                    has_value = bool(values) and (
                        any(bool(value) for value in values)
                        if spec.useful_result_kind == "nonempty_collection"
                        else bool(values[0])
                    )
                    useful.append(has_value)
                continue
            if call.status == "failure":
                useful.append(False)
                continue
            if call.status != "success":
                continue
            result = result_dict(call.result)
            if call.tool_name == "search_products" and isinstance(result.get("products"), list):
                useful.append(bool(result["products"]))
            elif call.tool_name == "get_product_details":
                product = result.get("product")
                if isinstance(product, dict) and product.get("product_id"):
                    useful.append(True)
                elif "error" in result:
                    useful.append(False)
            elif call.tool_name in {"add_to_cart", "checkout"} and isinstance(result.get("success"), bool):
                useful.append(result["success"])
        failed = len(useful) - sum(useful)
        issues = [f"{failed} call(s) failed or returned no usable result."] if failed else []
        if not useful:
            return DimensionScore(score=None, explanation="Tool results do not contain enough information to determine whether calls made useful progress.")
        return DimensionScore(score=sum(useful) / len(useful), explanation="Scores usable tool-specific outcomes; empty searches and reported failures do not count as progress.", issues=issues)
