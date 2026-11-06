"""OpenAI-compatible structured-output client, including DashScope compatibility."""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, TypeVar

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI
from pydantic import BaseModel

from .clock import active_monotonic

T = TypeVar("T", bound=BaseModel)


def _api_key_from_project(api_key_env: str) -> str | None:
    """Use the checkout's private key first for the GraphEvolve-specific name."""
    if api_key_env == "GRAPHEVOLVE_LLM_API_KEY":
        project_file = Path(__file__).resolve().parents[2] / ".env"
        if project_file.is_file():
            for line in project_file.read_text(encoding="utf-8-sig").splitlines():
                name, separator, value = line.partition("=")
                if separator and name.strip() == api_key_env:
                    return value.strip().strip('"\'') or None
    return os.environ.get(api_key_env)


class LLMDeadlineExceeded(RuntimeError):
    """The shared research deadline expired before an LLM artifact was returned."""


class LLMRequestTimeout(RuntimeError):
    """One provider request exceeded its local timeout before the research deadline."""


class LLMOutputValidationError(RuntimeError):
    """A response failed the artifact contract; no code edit was applied."""


class StructuredLLM(Protocol):
    def complete(self, system: str, user: str, response_model: type[T]) -> T: ...


class OpenAICompatibleLLM:
    """Uses an API key from the environment; never stores it in experiment artifacts."""

    # The orchestrator uses this capability flag to add a pre-execution
    # implementation review without forcing test doubles or lightweight local
    # providers to implement another response type.
    supports_implementation_review = True
    supports_coding_tools = True
    default_request_timeout_seconds = 300.0

    def __init__(
        self,
        model: str,
        api_key_env: str = "DASHSCOPE_API_KEY",
        base_url: str | None = None,
        log_path: str | Path | None = None,
        request_timeout_seconds: float = default_request_timeout_seconds,
        reasoning_effort_by_role: dict[str, str] | None = None,
        enable_coding_tools: bool = True,
    ) -> None:
        api_key = _api_key_from_project(api_key_env)
        if not api_key:
            raise RuntimeError(f"missing API key in environment variable {api_key_env}")
        self.model = model
        self.api_key_env = api_key_env
        self.supports_coding_tools = enable_coding_tools
        self.reasoning_effort_by_role = dict(reasoning_effort_by_role or {})
        self.log_path = Path(log_path) if log_path else None
        self.deadline: float | None = None
        self.api_wait_seconds = 0.0
        self.exclude_api_wait_from_budget = True
        if request_timeout_seconds <= 0:
            raise ValueError("request_timeout_seconds must be positive")
        self.request_timeout_seconds = float(request_timeout_seconds)
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url or "https://dashscope.aliyuncs.com/compatible-mode/v1",
            # The orchestration deadline already controls recovery. SDK-level
            # retries can silently repeat a full request beyond that budget.
            max_retries=0,
        )

    def set_deadline(self, deadline: float | None) -> None:
        """Set a monotonic deadline shared by planning and repair requests."""

        self.deadline = deadline

    def coding_tool_turn(self, messages: list[dict], tools: list[dict]) -> dict:
        """Return one coding turn with tool calls, retaining provider retry accounting."""
        class CodingToolTurn:
            pass

        for attempt in range(3):
            call_id = uuid.uuid4().hex
            started = active_monotonic()
            self._log_progress(call_id, CodingToolTurn, "started")
            kwargs = {"model": self.model, "messages": messages, "tools": tools,
                      "tool_choice": "auto", "timeout": self.request_timeout_seconds}
            effort = self.reasoning_effort_by_role.get("CodingToolTurn")
            if effort:
                kwargs["reasoning_effort"] = effort
            try:
                request_started = active_monotonic()
                try:
                    response = self.client.chat.completions.create(**kwargs)
                finally:
                    self.api_wait_seconds += active_monotonic() - request_started
            except APIStatusError as exc:
                self._log_call(call_id, CodingToolTurn, "", "", None, started,
                               error=f"{type(exc).__name__}: HTTP {exc.status_code}")
                if exc.status_code in (408, 409, 429, 500, 502, 503, 504) and attempt < 2:
                    retry_started = active_monotonic()
                    time.sleep(min(2 ** attempt, 4))
                    self.api_wait_seconds += active_monotonic() - retry_started
                    continue
                raise RuntimeError(f"LLM request failed: HTTP {exc.status_code}") from exc
            except (APITimeoutError, TimeoutError) as exc:
                self._log_call(call_id, CodingToolTurn, "", "", None, started,
                               error=f"LLMRequestTimeout: {type(exc).__name__}")
                if attempt < 2:
                    retry_started = active_monotonic()
                    time.sleep(min(2 ** attempt, 4))
                    self.api_wait_seconds += active_monotonic() - retry_started
                    continue
                raise LLMRequestTimeout("coding tool request timed out") from exc
            except APIConnectionError as exc:
                self._log_call(call_id, CodingToolTurn, "", "", None, started,
                               error=f"{type(exc).__name__}: connection failed")
                if attempt < 2:
                    retry_started = active_monotonic()
                    time.sleep(min(2 ** attempt, 4))
                    self.api_wait_seconds += active_monotonic() - retry_started
                    continue
                raise RuntimeError("LLM connection failed after retries") from exc
            except Exception as exc:
                self._log_call(call_id, CodingToolTurn, "", "", None, started,
                               error=f"{type(exc).__name__}: {str(exc)[:300]}")
                raise
            message = response.choices[0].message
            usage = response.usage.model_dump(mode="json") if response.usage else {}
            reasoning = getattr(message, "reasoning_content", None)
            if isinstance(reasoning, str):
                usage["reasoning_content_characters"] = len(reasoning)
            # Tool exchanges are logged as metadata, not repeated full context
            # or private reasoning; source changes remain in the plan artifact.
            recorded = {"content": message.content,
                        "tools": [item.function.name for item in (message.tool_calls or [])]}
            self._log_call(call_id, CodingToolTurn, "", "", json.dumps(recorded), started,
                           usage=usage or None)
            return message.model_dump(exclude_none=True)
        raise RuntimeError("coding tool request failed after retries")

    def complete(self, system: str, user: str, response_model: type[T]) -> T:
        """Request one typed artifact, retrying recoverable schema mistakes.

        OpenAI-compatible gateways sometimes return JSON that is syntactically
        valid but violates a nested validator (for example, a ``replace`` edit
        with an empty ``old_text``).  That is a model-output error, not a task
        failure, so give the model a bounded correction attempt before letting
        the research loop classify a genuine API or execution failure.
        """
        schema = response_model.model_json_schema()
        # Some OpenAI-compatible gateways accept `json_object` but do not enforce a
        # JSON Schema. Put the exact contract in the prompt as well, so the model
        # sees the required field names instead of inferring a free-form format.
        schema_prompt = (
            "\n\nReturn ONLY one valid JSON object. Use the exact field names and "
            "value types in this schema; do not rename, omit, or add top-level "
            "fields:\n"
            + json.dumps(schema, ensure_ascii=False, indent=2)
        )
        correction = ""
        previous_content = ""
        request_timeout_seconds = getattr(
            self, "request_timeout_seconds", self.default_request_timeout_seconds
        )
        for attempt in range(3):
            call_id = uuid.uuid4().hex
            started = active_monotonic()
            # Keep the response contract before changing task context so
            # successive calls of the same role can reuse a stable prefix.
            request_user = schema_prompt + "\n\n" + user + correction
            self._log_progress(call_id, response_model, "started")
            try:
                request_kwargs = {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": schema_prompt + "\n\n" + user},
                    ],
                    "response_format": {"type": "json_object"},
                    "temperature": 0.2 if attempt == 0 else 0.0,
                }
                effort = getattr(self, "reasoning_effort_by_role", {}).get(response_model.__name__)
                if effort:
                    request_kwargs["reasoning_effort"] = effort
                if correction:
                    request_kwargs["messages"].extend([
                        {"role": "assistant", "content": previous_content},
                        {"role": "user", "content": correction},
                    ])
                if self.deadline is not None:
                    remaining = self.deadline - active_monotonic()
                    if remaining <= 0:
                        raise TimeoutError("research budget exhausted before LLM request")
                    request_kwargs["timeout"] = max(
                        1.0, min(remaining, request_timeout_seconds)
                    )
                else:
                    request_kwargs["timeout"] = request_timeout_seconds
                request_started = active_monotonic()
                try:
                    response = self.client.chat.completions.create(**request_kwargs)
                finally:
                    self.api_wait_seconds = getattr(self, "api_wait_seconds", 0.0) + (
                        active_monotonic() - request_started
                    )
                content = response.choices[0].message.content or "{}"
                # Some compatible gateways return reasoning separately but omit
                # token details. Record only its length, never the reasoning.
                reasoning = getattr(response.choices[0].message, "reasoning_content", None)
                usage = (response.usage.model_dump(mode="json")
                         if getattr(response, "usage", None) else {})
                if isinstance(reasoning, str):
                    usage["reasoning_content_characters"] = len(reasoning)
            except LLMDeadlineExceeded:
                self._log_call(
                    call_id,
                    response_model,
                    system,
                    request_user,
                    None,
                    started,
                    error="LLMDeadlineExceeded: research budget exhausted",
                )
                raise
            except (APITimeoutError, TimeoutError) as exc:
                if self.deadline is not None and active_monotonic() >= self.deadline:
                    deadline_error = LLMDeadlineExceeded(
                        "research budget exhausted during LLM request"
                    )
                    self._log_call(
                        call_id,
                        response_model,
                        system,
                        request_user,
                        None,
                        started,
                        error=f"LLMDeadlineExceeded: {deadline_error}",
                    )
                    raise deadline_error from exc
                timeout_error = LLMRequestTimeout(
                    f"LLM request timed out after {request_timeout_seconds:.1f} seconds"
                )
                self._log_call(
                    call_id,
                    response_model,
                    system,
                    request_user,
                    None,
                    started,
                    error=f"LLMRequestTimeout: {timeout_error}",
                )
                if attempt < 2:
                    retry_started = active_monotonic()
                    time.sleep(min(2 ** attempt, 4))
                    self.api_wait_seconds = getattr(self, "api_wait_seconds", 0.0) + (
                        active_monotonic() - retry_started
                    )
                    continue
                raise timeout_error from exc
            except APIConnectionError as exc:
                self._log_call(call_id, response_model, system, request_user, None, started,
                               error=f"{type(exc).__name__}: connection failed")
                if attempt < 2:
                    retry_started = active_monotonic()
                    time.sleep(min(2 ** attempt, 4))
                    self.api_wait_seconds = getattr(self, "api_wait_seconds", 0.0) + (
                        active_monotonic() - retry_started
                    )
                    continue
                raise RuntimeError("LLM connection failed after retries") from exc
            except APIStatusError as exc:
                self._log_call(call_id, response_model, system, request_user, None, started,
                               error=f"{type(exc).__name__}: HTTP {exc.status_code}")
                if exc.status_code in (408, 409, 429, 500, 502, 503, 504) and attempt < 2:
                    retry_started = active_monotonic()
                    time.sleep(min(2 ** attempt, 4))
                    self.api_wait_seconds = getattr(self, "api_wait_seconds", 0.0) + (
                        active_monotonic() - retry_started
                    )
                    continue
                raise RuntimeError(f"LLM request failed: HTTP {exc.status_code}") from exc
            except Exception as exc:  # API errors remain visible to recovery.
                # If the gateway reports a timeout after the shared deadline,
                # preserve the semantic budget signal instead of wrapping it as
                # a generic API failure that can escape the research loop.
                if self.deadline is not None and active_monotonic() >= self.deadline:
                    deadline_error = LLMDeadlineExceeded(
                        "research budget exhausted during LLM request"
                    )
                    self._log_call(
                        call_id,
                        response_model,
                        system,
                        request_user,
                        None,
                        started,
                        error=f"LLMDeadlineExceeded: {deadline_error}",
                    )
                    raise deadline_error from exc
                self._log_call(
                    call_id,
                    response_model,
                    system,
                    request_user,
                    None,
                    started,
                    error=f"{type(exc).__name__}: {exc}",
                )
                raise RuntimeError(
                    f"LLM request failed: {type(exc).__name__}: {exc}"
                ) from exc
            try:
                parsed = response_model.model_validate_json(_json_object(content))
            except Exception as exc:
                self._log_call(
                    call_id,
                    response_model,
                    system,
                    request_user,
                    content,
                    started,
                    error=f"{type(exc).__name__}: {exc}",
                    usage=usage or None,
                )
                if attempt < 2:
                    previous_content = content
                    correction = (
                        "\n\nYour previous JSON failed validation with this error:\n"
                        f"{exc}\nReturn a corrected JSON object only. Preserve the research question. "
                        "For FileEdit, use operation=create only for an absent file; "
                        "for operation=replace provide a non-empty exact old_text snippet and symbol=null; "
                        "for operation=replace_symbol provide symbol and old_text=null. "
                        "Correct the failed fields in the previous response using the current source context."
                    )
                    continue
                raise LLMOutputValidationError(
                    f"LLM response did not match {response_model.__name__}: {str(exc)[:1800]}"
                ) from exc
            self._log_call(
                call_id,
                response_model,
                system,
                request_user,
                content,
                started,
                usage=usage or None,
            )
            return parsed
        raise RuntimeError(f"LLM response did not match {response_model.__name__}")

    def _log_call(
        self,
        call_id: str,
        response_model: type[T],
        system: str,
        user: str,
        response: str | None,
        started: float,
        error: str | None = None,
        usage: dict | None = None,
    ) -> None:
        if self.log_path is None:
            return
        record = {
            "call_id": call_id,
            "at": datetime.now(UTC).isoformat(),
            "model": self.model,
            "response_model": response_model.__name__,
            "elapsed_seconds": round(active_monotonic() - started, 3),
            "system": system,
            "user": user,
            "response": response,
            "error": error,
            "usage": usage,
        }
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._log_progress(call_id, response_model, "finished", error=error)

    def _log_progress(
        self, call_id: str, response_model: type[T], status: str, error: str | None = None
    ) -> None:
        """Record in-flight calls without exposing prompts or credentials."""
        if self.log_path is None:
            return
        record = {
            "call_id": call_id,
            "at": datetime.now(UTC).isoformat(),
            "model": self.model,
            "response_model": response_model.__name__,
            "status": status,
            "error": bool(error),
        }
        progress_path = self.log_path.with_name(self.log_path.stem + ".progress.jsonl")
        with progress_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _json_object(content: str) -> str:
    """Extract one JSON object from occasional fenced model output."""

    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", content, flags=re.DOTALL)
    candidate = fenced.group(1) if fenced else content.strip()
    json.loads(candidate)
    return candidate
