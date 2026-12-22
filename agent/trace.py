from __future__ import annotations

import json
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from pydantic import BaseModel, Field

_SENSITIVE_KEYS = frozenset({"api_key", "authorization", "openai_api_key", "token", "secret"})


class TokenUsage(BaseModel):
    """Token counts returned by the LLM provider."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class ToolCallTrace(BaseModel):
    """Observable record of a single tool invocation."""

    call_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    output: Any = None
    error: str | None = None
    duration_ms: float = 0.0


class IterationTrace(BaseModel):
    """Observable record of one LangChain model turn and its tool calls."""

    iteration: int
    llm_latency_ms: float
    token_usage: TokenUsage | None = None
    assistant_message: str | None = None
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)


class RunTrace(BaseModel):
    """Complete structured trace of an agent investigation and execution run."""

    run_id: str = Field(default_factory=lambda: _generate_run_id())
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"))
    user_request: str
    model: str
    store_api_url: str
    dry_run: bool = False
    status: str = "started"
    error: str | None = None
    iterations: list[IterationTrace] = Field(default_factory=list)
    deterministic_analysis: dict[str, Any] = Field(default_factory=dict)
    diagnosis: dict[str, Any] | None = None
    proposed_actions: list[dict[str, Any]] = Field(default_factory=list)
    policy_decisions: list[dict[str, Any]] = Field(default_factory=list)
    approval_decisions: list[dict[str, Any]] = Field(default_factory=list)
    http_retry_events: list[dict[str, Any]] = Field(default_factory=list)
    write_requests: list[dict[str, Any]] = Field(default_factory=list)
    verification_attempts: list[dict[str, Any]] = Field(default_factory=list)
    execution_outcomes: list[dict[str, Any]] = Field(default_factory=list)
    total_duration_ms: float = 0.0


class TraceCallbackHandler(BaseCallbackHandler):
    """LangChain callback handler capturing LLM latencies and per-tool durations."""

    def __init__(self) -> None:
        super().__init__()
        self._llm_starts: dict[uuid.UUID, float] = {}
        self._tool_starts: dict[uuid.UUID, tuple[float, str | None]] = {}
        self.llm_latencies_ms: list[float] = []
        self.tool_durations_by_call_id: dict[str, float] = {}

    def on_llm_start(
        self, serialized: dict[str, Any], prompts: list[str], *, run_id: uuid.UUID, **kwargs: Any
    ) -> None:
        self._llm_starts[run_id] = time.monotonic()

    def on_llm_end(self, response: Any, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        start = self._llm_starts.pop(run_id, None)
        if start is not None:
            self.llm_latencies_ms.append(round((time.monotonic() - start) * 1000.0, 2))

    def on_llm_error(self, error: BaseException, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        start = self._llm_starts.pop(run_id, None)
        if start is not None:
            self.llm_latencies_ms.append(round((time.monotonic() - start) * 1000.0, 2))

    def on_tool_start(
        self, serialized: dict[str, Any], input_str: str, *, run_id: uuid.UUID, **kwargs: Any
    ) -> None:
        call_id = kwargs.get("tool_call_id")
        self._tool_starts[run_id] = (
            time.monotonic(),
            str(call_id) if call_id is not None else None,
        )

    def on_tool_end(self, output: Any, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        start_info = self._tool_starts.pop(run_id, None)
        if start_info is None:
            return
        start, call_id = start_info
        target_id = call_id or getattr(output, "tool_call_id", None)
        if target_id:
            self.tool_durations_by_call_id[str(target_id)] = round(
                (time.monotonic() - start) * 1000.0, 2
            )

    def on_tool_error(self, error: BaseException, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        start_info = self._tool_starts.pop(run_id, None)
        if start_info is None:
            return
        start, call_id = start_info
        if call_id:
            self.tool_durations_by_call_id[call_id] = round((time.monotonic() - start) * 1000.0, 2)


def _extract_token_usage(message: AIMessage) -> TokenUsage | None:
    if message.usage_metadata:
        return TokenUsage(
            prompt_tokens=message.usage_metadata.get("input_tokens"),
            completion_tokens=message.usage_metadata.get("output_tokens"),
            total_tokens=message.usage_metadata.get("total_tokens"),
        )
    raw_usage = message.response_metadata.get("token_usage")
    if isinstance(raw_usage, dict):
        return TokenUsage(
            prompt_tokens=raw_usage.get("prompt_tokens"),
            completion_tokens=raw_usage.get("completion_tokens"),
            total_tokens=raw_usage.get("total_tokens"),
        )
    return None


def _parse_tool_output(content: Any) -> Any:
    if not isinstance(content, str):
        return content
    try:
        return json.loads(content)
    except ValueError:
        return content


def build_iterations_from_messages(
    messages: list[BaseMessage],
    handler: TraceCallbackHandler,
) -> list[IterationTrace]:
    """Reconstruct IterationTrace records from LangChain messages and callback timings."""
    tool_messages_by_id = {
        msg.tool_call_id: msg for msg in messages if isinstance(msg, ToolMessage)
    }
    iterations: list[IterationTrace] = []
    latencies = list(handler.llm_latencies_ms)

    for msg in messages:
        if not isinstance(msg, AIMessage):
            continue
        idx = len(iterations) + 1
        latency_ms = latencies.pop(0) if latencies else 0.0
        tool_traces: list[ToolCallTrace] = []

        for tc in msg.tool_calls:
            call_id = str(tc.get("id") or "")
            tool_msg = tool_messages_by_id.get(call_id)
            content_str = str(tool_msg.content) if tool_msg is not None else ""
            is_error = bool(
                tool_msg is not None
                and (
                    tool_msg.status == "error"
                    or content_str.startswith(("Error: Failed to parse", "Failed to parse"))
                )
            )
            parsed_out = _parse_tool_output(tool_msg.content) if tool_msg is not None else None
            tool_traces.append(
                ToolCallTrace(
                    call_id=call_id,
                    tool_name=str(tc.get("name") or ""),
                    arguments=dict(tc.get("args") or {}),
                    output=None if is_error else parsed_out,
                    error=content_str if is_error else None,
                    duration_ms=handler.tool_durations_by_call_id.get(call_id, 0.0),
                )
            )

        text_content = msg.content if isinstance(msg.content, str) and msg.content.strip() else None
        iterations.append(
            IterationTrace(
                iteration=idx,
                llm_latency_ms=latency_ms,
                token_usage=_extract_token_usage(msg),
                assistant_message=text_content,
                tool_calls=tool_traces,
            )
        )

    return iterations


def _generate_run_id() -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    suffix = uuid.uuid4().hex[:8]
    return f"run-{stamp}-{suffix}"


def _redact_secrets(value: Any) -> Any:
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            if str(key).lower() in _SENSITIVE_KEYS:
                cleaned[key] = "[REDACTED]"
            else:
                cleaned[key] = _redact_secrets(item)
        return cleaned
    if isinstance(value, list):
        return [_redact_secrets(item) for item in value]
    return value


def save_trace(trace: RunTrace, traces_dir: Path | str = Path("traces")) -> Path:
    """Serialize a sanitized RunTrace to a JSON file in traces_dir."""
    directory = Path(traces_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{trace.run_id}.json"
    sanitized = _redact_secrets(trace.model_dump(mode="json"))
    path.write_text(json.dumps(sanitized, indent=2), encoding="utf-8")
    return path
