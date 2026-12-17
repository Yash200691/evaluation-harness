"""Shared helpers for deterministic trajectory evaluators."""

import ast
import json
from typing import Any


def result_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        # LangChain ToolMessage records are serialized as {content: "...", ...}.
        # Decode structured JSON content so evaluators can inspect the actual
        # tool result instead of treating wrapper metadata as the outcome.
        content = value.get("content")
        if isinstance(content, str):
            parsed_content = result_dict(content)
            if parsed_content:
                return parsed_content
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except (ValueError, TypeError):
            try:
                parsed = ast.literal_eval(value)
                return parsed if isinstance(parsed, dict) else {}
            except (ValueError, SyntaxError, TypeError):
                return {}
    return {}


def call_succeeded(call: Any) -> bool | None:
    if call.status not in {"success", "failure"}:
        return None
    if call.status == "failure":
        return False
    result = result_dict(call.result)
    return result.get("success") is not False and "error" not in result


def tool_calls_in_invocation_order(calls: list[Any]) -> list[Any]:
    indexed = enumerate(calls)
    return [call for _, call in sorted(indexed, key=lambda item: (
        item[1].sequence_id if item[1].sequence_id is not None else item[0]
    ))]
