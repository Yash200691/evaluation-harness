"""Checks known argument types, ranges, and explicit request constraints."""

import re
from numbers import Real

from src.agent_eval.models.trajectory_evaluation import DimensionScore
from src.agent_eval.evaluation.rules_common import result_dict
from src.agent_eval.evaluation.tool_registry import SHOPPING_TOOL_REGISTRY, ToolRegistry


def extract_constraints(text: str | None) -> dict:
    lower = (text or "").lower()
    constraints = {}
    if "laptop" in lower:
        constraints["category"] = "laptop"
    # Permit currency symbols (including INR) without coupling to one encoding.
    price = re.search(r"(?:under|below|less than|maximum|max(?:imum)?(?: price)?(?: of)?)\s*[^\d]*([\d,]+)", lower)
    if price:
        constraints["max_price"] = float(price.group(1).replace(",", ""))
    ram = re.search(r"(\d+)\s*gb", lower)
    if ram:
        constraints["min_ram"] = int(ram.group(1))
    return constraints


class ArgumentEvaluator:
    def __init__(self, registry: ToolRegistry | None = None):
        self.registry = registry or SHOPPING_TOOL_REGISTRY

    def evaluate(self, calls: list, user_request: str | None = None) -> DimensionScore:
        if self.registry is not SHOPPING_TOOL_REGISTRY:
            return self._evaluate_registered(calls)
        checks: list[bool] = []
        constraints = extract_constraints(user_request)
        observed_product_ids: set[str] = set()
        for call in calls:
            args = call.arguments or {}
            if call.tool_name == "search_products":
                if "category" in args and args["category"] is not None:
                    checks.append(isinstance(args["category"], str) and bool(args["category"].strip()))
                if "max_price" in args and args["max_price"] is not None:
                    checks.append(isinstance(args["max_price"], Real) and not isinstance(args["max_price"], bool) and args["max_price"] > 0)
                if "min_ram" in args and args["min_ram"] is not None:
                    checks.append(isinstance(args["min_ram"], int) and not isinstance(args["min_ram"], bool) and args["min_ram"] > 0)
                for key, expected in constraints.items():
                    if key not in args:
                        checks.append(False)
                    elif key == "category":
                        checks.append(isinstance(args[key], str) and args[key] == expected)
                    elif key == "max_price":
                        checks.append(isinstance(args[key], Real) and not isinstance(args[key], bool) and args[key] <= expected)
                    else:
                        checks.append(isinstance(args[key], int) and not isinstance(args[key], bool) and args[key] >= expected)
                products = result_dict(call.result).get("products", [])
                if isinstance(products, list):
                    observed_product_ids.update(
                        product["product_id"] for product in products
                        if isinstance(product, dict) and isinstance(product.get("product_id"), str)
                    )
            elif call.tool_name == "add_to_cart":
                checks.extend([
                    isinstance(args.get("product_id"), str) and bool(args.get("product_id")),
                    isinstance(args.get("quantity"), int) and not isinstance(args.get("quantity"), bool) and args.get("quantity", 0) > 0,
                ])
                if observed_product_ids:
                    checks.append(args.get("product_id") in observed_product_ids)
                # Stock failures do not invalidate otherwise valid arguments.
            elif call.tool_name == "get_product_details":
                checks.append(isinstance(args.get("product_id"), str) and bool(args.get("product_id")))
                if observed_product_ids:
                    checks.append(args.get("product_id") in observed_product_ids)
                detail_result = result_dict(call.result)
                if "error" in detail_result:
                    checks.append(False)
                product = detail_result.get("product")
                if isinstance(product, dict) and isinstance(product.get("product_id"), str):
                    observed_product_ids.add(product["product_id"])
        if not checks:
            return DimensionScore(score=None, explanation="No arguments had a verifiable constraint.")
        failed = ["One or more supplied arguments were invalid or did not preserve explicit user constraints."] if not all(checks) else []
        return DimensionScore(score=sum(checks) / len(checks), explanation="Checks tool argument types and ranges plus recognized request constraints.", issues=failed)

    def _evaluate_registered(self, calls: list) -> DimensionScore:
        checks: list[bool] = []
        for call in calls:
            spec = self.registry.get(call.tool_name)
            if spec is None:
                continue
            arguments = call.arguments or {}
            for name, definition in spec.arguments.items():
                if definition.required and name not in arguments:
                    checks.append(False)
            for name, value in arguments.items():
                definition = spec.arguments.get(name)
                if definition is None:
                    checks.append(False)
                    continue
                if value is None:
                    checks.append(definition.nullable)
                    continue
                type_checks = {
                    "string": lambda item: isinstance(item, str),
                    "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
                    "number": lambda item: isinstance(item, Real) and not isinstance(item, bool),
                    "boolean": lambda item: isinstance(item, bool),
                    "object": lambda item: isinstance(item, dict),
                    "array": lambda item: isinstance(item, list),
                }
                valid = type_checks[definition.value_type](value)
                if valid and definition.minimum is not None:
                    valid = value >= definition.minimum
                if valid and definition.maximum is not None:
                    valid = value <= definition.maximum
                if valid and definition.allowed_values is not None:
                    valid = value in definition.allowed_values
                checks.append(valid)
        if not checks:
            return DimensionScore(score=None, explanation="No registered arguments provide verifiable evidence.")
        issues = [] if all(checks) else ["One or more arguments do not match the registered tool schema."]
        return DimensionScore(score=sum(checks) / len(checks), explanation="Checks registered tool argument types, required fields, and declared ranges.", issues=issues)
