"""Optional LLM-as-a-judge for contextual trajectory quality findings."""

from __future__ import annotations

import json
from typing import Any

from src.agent_eval.models.run_result import RunResult
from src.agent_eval.models.trajectory_evaluation import LLMJudgeResult


class LLMTrajectoryJudge:
    """Uses an injected chat model; never required for rule-based evaluation."""

    def __init__(self, model: Any):
        self.model = model

    @classmethod
    def from_groq_environment(cls) -> "LLMTrajectoryJudge":
        """Build a live ChatGroq judge using GROQ_API_KEY and MODEL_NAME_A."""
        from src.agent_eval.agent.llm import create_llm

        model = create_llm().with_structured_output(LLMJudgeResult)
        return cls(model)

    def evaluate(self, run: RunResult, user_request: str) -> LLMJudgeResult:
        observed = {
            "request": user_request,
            "tool_calls": [call.model_dump(mode="json") for call in run.trajectory.tool_calls],
            "final_response": run.final_response,
            "run_success": run.success,
        }
        messages = [
            {"role": "system", "content": "Assess only observable actions and outcomes. Multiple valid paths may exist. Do not infer private reasoning or propose one exact ideal sequence. Return structured findings, one dimension_judgment for each of tool_selection, argument_correctness, execution_order, tool_effectiveness, redundancy, and error_recovery, and an overall_quality_rating from 1 to 5. Use positive, negative, or unclear when evidence is insufficient."},
            {"role": "user", "content": json.dumps(observed, default=str)},
        ]
        response = self.model.invoke(messages)
        if isinstance(response, LLMJudgeResult):
            return response
        content = getattr(response, "content", response)
        if isinstance(content, list):
            content = "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
        if isinstance(content, dict):
            data = content
        else:
            raw = str(content).strip()
            if raw.startswith("```json"):
                raw = raw[7:]
            if raw.startswith("```"):
                raw = raw[3:]
            if raw.endswith("```"):
                raw = raw[:-3]
            data = json.loads(raw.strip())
        return LLMJudgeResult.model_validate(data)
