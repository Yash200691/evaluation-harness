"""Flags identical repeated calls without claiming every repeat is wasteful."""

import json

from src.agent_eval.models.trajectory_evaluation import DimensionScore
from src.agent_eval.evaluation.rules_common import result_dict
from src.agent_eval.evaluation.tool_registry import SHOPPING_TOOL_REGISTRY, ToolRegistry


def _previous_call_useful(call) -> bool:
    if call.status != "success":
        return False
    result = result_dict(call.result)
    if call.tool_name == "search_products":
        return isinstance(result.get("products"), list) and bool(result["products"])
    if call.tool_name == "get_product_details":
        product = result.get("product")
        return isinstance(product, dict) and bool(product.get("product_id"))
    if call.tool_name == "checkout":
        return result.get("success") is True
    return False


class RedundancyEvaluator:
    def __init__(self, registry: ToolRegistry | None = None):
        self.registry = registry or SHOPPING_TOOL_REGISTRY

    def evaluate(self, calls: list) -> DimensionScore:
        if not calls:
            return DimensionScore(score=None, explanation="No tool calls are available to assess redundancy.")
        duplicate_count = 0
        for index, call in enumerate(calls):
            if self.registry is not SHOPPING_TOOL_REGISTRY:
                spec = self.registry.get(call.tool_name)
                if spec is None or spec.repeated_use_policy == "allow" or index == 0:
                    continue
                previous = calls[index - 1]
                previous_spec = self.registry.get(previous.tool_name)
                signature = (call.tool_name, json.dumps(call.arguments, sort_keys=True, default=str))
                previous_signature = (previous.tool_name, json.dumps(previous.arguments, sort_keys=True, default=str))
                if signature == previous_signature and _registered_call_useful(previous, previous_spec):
                    duplicate_count += 1
                continue
            # A same-argument retry after an unhelpful result can be justified;
            # calls separated by other observations may also have new context.
            if index == 0 or call.tool_name == "add_to_cart":
                continue
            previous = calls[index - 1]
            signature = (call.tool_name, json.dumps(call.arguments, sort_keys=True, default=str))
            previous_signature = (previous.tool_name, json.dumps(previous.arguments, sort_keys=True, default=str))
            if signature == previous_signature and _previous_call_useful(previous):
                duplicate_count += 1
        issues = [f"{duplicate_count} immediately repeated identical call(s) followed a useful result."] if duplicate_count else []
        return DimensionScore(score=max(0.0, 1 - duplicate_count / len(calls)), explanation="Only an immediate repeat after a useful read-only result or checkout is penalized; retries after unhelpful results and repeated cart additions are preserved.", issues=issues)


def _registered_call_useful(call, spec) -> bool:
    if spec is None or call.status != "success" or not spec.useful_result_path:
        return False
    from src.agent_eval.evaluation.tool_registry import result_path_values
    values = result_path_values(result_dict(call.result), spec.useful_result_path)
    return bool(values) and (any(bool(value) for value in values) if spec.useful_result_kind == "nonempty_collection" else bool(values[0]))
