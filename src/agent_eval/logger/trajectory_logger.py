import json
import ast
import time
import threading

from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

from src.agent_eval.models.tool_call import ToolCallRecord


class TrajectoryLogger(BaseCallbackHandler):
    """
    Captures tool execution events from the LangGraph agent.

    Records:
    - Tool name
    - Tool arguments
    - Tool result
    - Execution status
    - Errors
    - Start and completion timestamps
    - Execution latency
    """

    def __init__(self):
        self.tool_calls: list[ToolCallRecord] = []

        # Stores information about tools currently executing.
        # Key: LangChain tool execution run_id
        self.pending_calls: dict[UUID, dict[str, Any]] = {}

        # Protect shared data during concurrent tool execution.
        self.lock = threading.Lock()
        self._next_sequence_id = 0

    # --------------------------------------------------
    # 1. Tool Start Event
    # --------------------------------------------------

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any
    ) -> None:

        tool_name = serialized.get("name", "unknown_tool")

        # Callback input may be JSON or LangChain's Python-style dict string.
        try:
            arguments = json.loads(input_str)
        except (json.JSONDecodeError, TypeError):
            try:
                arguments = ast.literal_eval(input_str)
            except (ValueError, SyntaxError, TypeError):
                arguments = {"input": input_str}

        if not isinstance(arguments, dict):
            arguments = {"input": arguments}

        started_at = datetime.now(timezone.utc)
        start_time = time.perf_counter()

        with self.lock:
            sequence_id = self._next_sequence_id
            self._next_sequence_id += 1
            self.pending_calls[run_id] = {
                "tool_name": tool_name,
                "arguments": arguments,
                "started_at": started_at,
                "start_time": start_time,
                "sequence_id": sequence_id
            }

    # --------------------------------------------------
    # 2. Tool Success Event
    # --------------------------------------------------

    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any
    ) -> None:

        completed_at = datetime.now(timezone.utc)

        with self.lock:
            call_data = self.pending_calls.pop(run_id, None)

            if call_data is None:
                return

            execution_time_ms = (
                time.perf_counter() - call_data["start_time"]
            ) * 1000

            record = ToolCallRecord(
                tool_name=call_data["tool_name"],
                arguments=call_data["arguments"],
                result=output,
                status="success",
                error=None,
                started_at=call_data["started_at"],
                completed_at=completed_at,
                execution_time_ms=execution_time_ms,
                sequence_id=call_data["sequence_id"],
            )

            self.tool_calls.append(record)

    # --------------------------------------------------
    # 3. Tool Failure Event
    # --------------------------------------------------

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any
    ) -> None:

        completed_at = datetime.now(timezone.utc)

        with self.lock:
            call_data = self.pending_calls.pop(run_id, None)

            if call_data is None:
                return

            execution_time_ms = (
                time.perf_counter() - call_data["start_time"]
            ) * 1000

            record = ToolCallRecord(
                tool_name=call_data["tool_name"],
                arguments=call_data["arguments"],
                result=None,
                status="failure",
                error=str(error),
                started_at=call_data["started_at"],
                completed_at=completed_at,
                execution_time_ms=execution_time_ms,
                sequence_id=call_data["sequence_id"],
            )

            self.tool_calls.append(record)

    # --------------------------------------------------
    # 4. Retrieve Recorded Tool Calls
    # --------------------------------------------------

    def get_tool_calls(self) -> list[ToolCallRecord]:
        """
        Return all recorded tool executions.
        """

        with self.lock:
            return sorted(self.tool_calls, key=lambda call: call.sequence_id if call.sequence_id is not None else -1)

    # --------------------------------------------------
    # 5. Reset Logger
    # --------------------------------------------------

    def reset(self) -> None:
        """
        Clear recorded tool calls and pending executions.
        """

        with self.lock:
            self.tool_calls.clear()
            self.pending_calls.clear()
            self._next_sequence_id = 0
