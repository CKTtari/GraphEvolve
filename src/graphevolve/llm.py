"""OpenAI-compatible structured-output client, including DashScope compatibility."""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, TypeVar

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI
from pydantic import BaseModel

from .budget import TokenBudget
from .clock import active_monotonic

T = TypeVar("T", bound=BaseModel)


def project_llm_setting(name: str, default: str | None = None) -> str | None:
    """Read project-scoped settings without modifying the process environment."""
    project_file = Path(__file__).resolve().parents[2] / '.env'
    if project_file.is_file():
        for line in project_file.read_text(encoding='utf-8-sig').splitlines():
            key, separator, value = line.partition('=')
            if separator and key.strip() == name:
                return value.strip().strip('\"\'') or default
    return os.environ.get(name, default)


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


class LLMTransientError(RuntimeError):
    """A temporary provider failure can be retried without losing the session."""


class LLMOutputValidationError(RuntimeError):
    """A response failed the artifact contract; no code edit was applied."""


def _retryable_status_error(exc: APIStatusError) -> bool:
    """Some gateways mislabel a truncated upstream request as HTTP 400."""
    return exc.status_code in (408, 409, 429, 500, 502, 503, 504) or (
        exc.status_code == 400 and "11101" in str(exc) and "unexpected EOF" in str(exc))


def _balance_error(exc: APIStatusError) -> bool:
    text = str(exc).lower()
    return exc.status_code in (402, 403) and any(
        marker in text for marker in ("insufficient balance", "billing_error", "余额不足"))


def request_with_balance_wait(create: Callable, *, status_path: Path | None = None,
                              retry_seconds: float = 60, check_budget: Callable | None = None):
    """Retain the current request during billing or temporary service outages.

    Callers time this entire function as API waiting, including backoff. It
    neither modifies the request nor records tokens for a rejected request.
    HTTP service outages and connection resets wait visibly instead of
    exhausting schema retries. Explicit request timeouts retain their separate
    recovery policy.
    Invalid requests and gateway HTTP400 errors keep their existing
    recovery/error policy. A 403 is treated as a transient provider gate;
    persistent credential errors must be surfaced by the operator. Waiting is interruptible.
    """
    wait_id = uuid.uuid4().hex
    failures = 0
    service_failures = 0
    last_http_status = None
    failure_kind = None
    waiting_started = None

    def status(state: str) -> None:
        record = {"at": datetime.now(UTC).isoformat(), "state": state,
                  "wait_id": wait_id, "billing_failures": failures,
                  "service_failures": service_failures, "http_status": last_http_status,
                  "failure_kind": failure_kind,
                  "retry_seconds": retry_seconds,
                  "waiting_seconds": (active_monotonic() - waiting_started
                                      if waiting_started is not None else 0)}
        if status_path is not None:
            status_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = status_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(record), encoding="utf8")
            temporary.replace(status_path)
            with status_path.with_suffix(".events.jsonl").open("a", encoding="utf8") as handle:
                handle.write(json.dumps(record) + "\n")

    try:
        while True:
            if check_budget:
                check_budget()
            try:
                result = create()
            except APITimeoutError:
                raise
            except (APIStatusError, APIConnectionError) as exc:
                billing = isinstance(exc, APIStatusError) and _balance_error(exc)
                if isinstance(exc, APIStatusError) and not billing and exc.status_code not in (403, 408, 409, 429, 500, 502, 503, 504):
                    raise
                last_http_status = exc.status_code if isinstance(exc, APIStatusError) else None
                failure_kind = "http_error" if isinstance(exc, APIStatusError) else "connection_error"
                if billing:
                    failures += 1
                else:
                    service_failures += 1
                if waiting_started is None:
                    waiting_started = active_monotonic()
                status("waiting_for_balance" if billing else "waiting_for_service")
                if retry_seconds > 0:
                    time.sleep(retry_seconds)
                continue
            if failures or service_failures:
                status("ready")
            return result
    except BaseException:
        if failures or service_failures:
            status("interrupted")
        raise


class StructuredLLM(Protocol):
    def complete(self, system: str, user: str, response_model: type[T]) -> T: ...


def _generation_schema(response_model: type[BaseModel]) -> dict:
    schema = response_model.model_json_schema()
    if response_model.__name__ in {'CandidateProposalArtifact', 'ResearchPlanArtifact', 'ResearchActionArtifact',
                                  'ResearchActionWithoutRemeasurement', 'ResearchDecisionSlate'}:
        # Legacy saved artifacts may omit descriptors. Newly generated methods
        # need them for graph identity; missing metadata is not narrow research.
        for name, fields in (('ChangeRequestArtifact', ['method']),
                             ('MethodDescriptor', ['family', 'components', 'changed_factors'])):
            definition = schema['$defs'][name]
            definition['required'] = list(dict.fromkeys([*definition.get('required', []), *fields]))
    return schema


class OpenAICompatibleLLM:
    """Uses an API key from the environment; never stores it in experiment artifacts."""

    # The orchestrator uses this capability flag to add a pre-execution
    # implementation review without forcing test doubles or lightweight local
    # providers to implement another response type.
    supports_implementation_review = True
    supports_coding_tools = True
    supports_joint_research_planning = True
    supports_research_actions = True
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
        structured_output_mode: str = 'json',
    ) -> None:
        api_key = _api_key_from_project(api_key_env)
        if not api_key:
            raise RuntimeError(f"missing API key in environment variable {api_key_env}")
        self.model = model
        self.api_key_env = api_key_env
        self.supports_coding_tools = enable_coding_tools
        if structured_output_mode not in ('json', 'tool'):
            raise ValueError('structured_output_mode must be json or tool')
        self.structured_output_mode = structured_output_mode
        self.reasoning_effort_by_role = dict(reasoning_effort_by_role or {})
        self.log_path = Path(log_path) if log_path else None
        self.deadline: float | None = None
        self.api_wait_seconds = 0.0
        self.token_budget: TokenBudget | None = None
        self.artifact_cost_seconds: dict[str, float] = {}
        self.resource_limit_seconds: float | None = None
        self.resource_started = active_monotonic()
        self.exclude_api_wait_from_budget = True
        if request_timeout_seconds <= 0:
            raise ValueError("request_timeout_seconds must be positive")
        self.request_timeout_seconds = float(request_timeout_seconds)
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url or (project_llm_setting('GRAPHEVOLVE_LLM_BASE_URL')
                if api_key_env == 'GRAPHEVOLVE_LLM_API_KEY' else None)
                or "https://dashscope.aliyuncs.com/compatible-mode/v1",
            # The orchestration deadline already controls recovery. SDK-level
            # retries can silently repeat a full request beyond that budget.
            max_retries=0,
        )

    def _request(self, **kwargs):
        log_path = getattr(self, 'log_path', None)
        remaining = getattr(self, 'request_remaining_seconds', None)
        def create():
            options = dict(kwargs)
            if callable(remaining):
                self._check_resource_budget()
                output_remaining = getattr(self, 'request_output_tokens_remaining', None)
                if callable(output_remaining):
                    options['max_tokens'] = min(options.get('max_tokens', 32768), max(1, output_remaining()))
            return self.client.chat.completions.create(**options)
        self.inflight_api_started = active_monotonic()
        try:
            return request_with_balance_wait(
                create,
                status_path=Path(log_path).with_name('api_status.json') if log_path else None,
                retry_seconds=0 if callable(remaining) else 60,
                check_budget=self._check_resource_budget if callable(remaining) else None,
            )
        finally:
            self.inflight_api_started = None

    def _reasoning_options(self, role: str) -> dict:
        effort = getattr(self, 'reasoning_effort_by_role', {}).get(role)
        return {'reasoning_effort': effort} if effort else {}

    def set_deadline(self, deadline: float | None) -> None:
        """Set a monotonic deadline shared by planning and repair requests."""

        self.deadline = deadline

    def _check_resource_budget(self) -> None:
        remaining = getattr(self, 'request_remaining_seconds', None)
        if callable(remaining):
            if remaining() <= 0:
                raise LLMDeadlineExceeded('Local research or independent token limit exhausted')
            return
        if getattr(self, 'resource_limit_seconds', None) is None:
            return
        spent = active_monotonic() - self.resource_started - self.api_wait_seconds
        spent += self.token_budget.seconds if self.token_budget else 0
        if spent >= self.resource_limit_seconds:
            raise LLMDeadlineExceeded('Local time plus token-equivalent budget exhausted')

    @property
    def coding_delivery_reserve_seconds(self) -> float:
        if callable(getattr(self, 'request_remaining_seconds', None)):
            # Provider latency must not change the local-compute handoff reserve.
            return 60.0
        costs = getattr(self, 'artifact_duration_seconds', {}) if callable(
            getattr(self, 'research_clock', None)) else getattr(self, 'artifact_cost_seconds', {})
        # Allow two review packets, assessment and local execution. These are
        # observed token costs, not provider latency or an experiment timeout.
        return max(300.0, 2 * costs.get('ImplementationReviewArtifact', 0.0)
                   + costs.get('AssessmentArtifact', 0.0) + 60.0)

    def coding_tool_turn(self, messages: list[dict], tools: list[dict]) -> dict:
        """Return one coding turn with tool calls, retaining provider retry accounting."""
        class CodingToolTurn:
            pass

        for attempt in range(3):
            self._check_resource_budget()
            call_id = uuid.uuid4().hex
            started = active_monotonic()
            self._log_progress(call_id, CodingToolTurn, "started")
            kwargs = {"model": self.model, "messages": messages, "tools": tools,
                      "tool_choice": getattr(self, 'coding_tool_choice', 'auto'),
                      "timeout": self.request_timeout_seconds}
            kwargs.update(self._reasoning_options("CodingToolTurn"))
            self._log_coding_request(call_id, kwargs)
            try:
                request_started = active_monotonic()
                try:
                    response = self._request(**kwargs)
                finally:
                    self.api_wait_seconds += active_monotonic() - request_started
            except APIStatusError as exc:
                self._log_call(call_id, CodingToolTurn, "", "", None, started,
                               error=f"{type(exc).__name__}: HTTP {exc.status_code}"
                               + (" gateway request truncated (11101)" if exc.status_code == 400
                                  and _retryable_status_error(exc) else ""))
                if _retryable_status_error(exc) and attempt < 2:
                    retry_started = active_monotonic()
                    time.sleep(min(2 ** attempt, 4))
                    self.api_wait_seconds += active_monotonic() - retry_started
                    continue
                if _retryable_status_error(exc):
                    raise LLMTransientError(f"LLM request failed: HTTP {exc.status_code}") from exc
                raise RuntimeError(f"LLM request failed: HTTP {exc.status_code}") from exc
            except (APITimeoutError, TimeoutError) as exc:
                self._log_call(call_id, CodingToolTurn, "", "", None, started,
                               error=f"LLMRequestTimeout: {type(exc).__name__}")
                if attempt < 2:
                    retry_started = active_monotonic()
                    time.sleep(min(2 ** attempt, 4))
                    self.api_wait_seconds += active_monotonic() - retry_started
                    continue
                raise LLMTransientError("coding tool request timed out") from exc
            except APIConnectionError as exc:
                self._log_call(call_id, CodingToolTurn, "", "", None, started,
                               error=f"{type(exc).__name__}: connection failed")
                if attempt < 2:
                    retry_started = active_monotonic()
                    time.sleep(min(2 ** attempt, 4))
                    self.api_wait_seconds += active_monotonic() - retry_started
                    continue
                raise LLMTransientError("LLM connection failed after retries") from exc
            except Exception as exc:
                self._log_call(call_id, CodingToolTurn, "", "", None, started,
                               error=f"{type(exc).__name__}: {str(exc)[:300]}")
                raise
            message = response.choices[0].message
            usage = response.usage.model_dump(mode="json") if response.usage else {}
            if getattr(self, 'token_budget', None):
                self.token_budget.record(usage)
            context_chars: dict[str, int] = {}
            for context_message in messages:
                role = str(context_message.get("role", "unknown"))
                context_chars[role] = context_chars.get(role, 0) + len(
                    json.dumps(context_message, ensure_ascii=False)
                )
            usage["context_chars_by_role"] = context_chars
            usage["context_assistant_tool_calls_chars"] = sum(
                len(json.dumps(m.get("tool_calls"), ensure_ascii=False))
                for m in messages if m.get("role") == "assistant" and m.get("tool_calls")
            )
            usage["context_assistant_reasoning_chars"] = sum(
                len(str(m.get("reasoning_content") or ""))
                for m in messages if m.get("role") == "assistant"
            )
            usage["context_tool_schema_chars"] = len(json.dumps(tools, ensure_ascii=False))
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
        schema = _generation_schema(response_model)
        # Some OpenAI-compatible gateways accept `json_object` but do not enforce a
        # JSON Schema. Put the exact contract in the prompt as well, so the model
        # sees the required field names instead of inferring a free-form format.
        schema_prompt = (
            "\n\nReturn ONLY one valid JSON object. Use the exact field names and "
            "value types in this schema; do not rename, omit, or add top-level "
            "fields:\n"
            + json.dumps(schema, ensure_ascii=False, indent=2)
        )
        artifact_tools = getattr(self, 'structured_output_mode', 'json') == 'tool'
        if artifact_tools:
            schema_prompt = '\nSubmit the requested artifact with submit_artifact. Omit fields irrelevant to the chosen action.'
        correction = ""
        previous_content = ""
        previous_reasoning = None
        use_artifact_tool = artifact_tools
        request_timeout_seconds = getattr(
            self, "request_timeout_seconds", self.default_request_timeout_seconds
        )
        for attempt in range(3):
            self._check_resource_budget()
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
                request_kwargs.update(self._reasoning_options(response_model.__name__))
                if use_artifact_tool:
                    # A gateway can ignore json_object and return prose. Change
                    # the transport, keeping the exact task and artifact schema.
                    request_kwargs.pop("response_format")
                    request_kwargs["tools"] = [{"type": "function", "function": {
                        "name": "submit_artifact", "description": "Submit the requested structured artifact.",
                        "parameters": schema,
                    }}]
                    request_kwargs["tool_choice"] = {
                        "type": "function", "function": {"name": "submit_artifact"}}
                if correction:
                    previous_message = {"role": "assistant", "content": previous_content}
                    if previous_reasoning is not None:
                        previous_message["reasoning_content"] = previous_reasoning
                    request_kwargs["messages"].extend([
                        previous_message,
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
                self._log_coding_request(call_id, request_kwargs, trace_name='structured_requests.jsonl')
                request_started = active_monotonic()
                try:
                    response = self._request(**request_kwargs)
                finally:
                    self.api_wait_seconds = getattr(self, "api_wait_seconds", 0.0) + (
                        active_monotonic() - request_started
                    )
                message = response.choices[0].message
                content = message.content or ""
                if use_artifact_tool:
                    submissions = [item for item in (getattr(message, "tool_calls", None) or [])
                                   if item.function.name == "submit_artifact"]
                    if len(submissions) == 1:
                        content = submissions[0].function.arguments
                response_metadata = {
                    'id': getattr(response, 'id', None),
                    'model': getattr(response, 'model', None),
                    'finish_reason': getattr(response.choices[0], 'finish_reason', None),
                    'usage_reported': getattr(response, 'usage', None) is not None,
                }
                # Some compatible gateways return reasoning separately but omit
                # token details. Record only its length, never the reasoning.
                reasoning = getattr(response.choices[0].message, "reasoning_content", None)
                usage = (response.usage.model_dump(mode="json")
                         if getattr(response, "usage", None) else {})
                if getattr(self, 'token_budget', None):
                    self.token_budget.record(usage)
                    measured_cost = TokenBudget(self.token_budget.equivalent_tokens_per_minute)
                    measured_cost.record(usage)
                    costs = self.__dict__.setdefault('artifact_cost_seconds', {})
                    role = response_model.__name__
                    costs[role] = max(costs.get(role, 0.0), measured_cost.seconds)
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
                               error=f"{type(exc).__name__}: HTTP {exc.status_code}"
                               + (" gateway request truncated (11101)" if exc.status_code == 400
                                  and _retryable_status_error(exc) else ""))
                if _retryable_status_error(exc) and attempt < 2:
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
            if not content.strip():
                # There is no malformed artifact to correct. Re-sending blank
                # assistant text plus schema repair instructions only grows the
                # request and misclassifies an absent answer as research failure.
                self._log_call(call_id, response_model, system, request_user, content, started,
                               error='LLMTransientError: provider returned an empty answer',
                               usage=usage or None, response_metadata=response_metadata)
                if attempt < 2:
                    retry_started = active_monotonic()
                    time.sleep(min(2 ** attempt, 4))
                    self.api_wait_seconds += active_monotonic() - retry_started
                    continue
                raise LLMTransientError('Provider returned an empty answer after three attempts')
            try:
                payload = json.loads(_json_object(content))
                # Some gateways wrap the arguments to submit_artifact in a
                # single named envelope. Validate the inner payload as usual.
                if (use_artifact_tool and isinstance(payload, dict) and set(payload) == {'artifact'}
                        and 'artifact' not in response_model.model_fields):
                    inner = payload['artifact']
                    if isinstance(inner, str):
                        inner = json.loads(inner)
                    if isinstance(inner, dict):
                        payload = inner
                parsed = response_model.model_validate(payload)
                if response_model.__name__ == 'CandidateProposalArtifact':
                    for candidate in payload.get('candidates', []):
                        method = candidate.get('method') or {}
                        if (not method.get('family') or method.get('family') == 'unspecified'
                                or not method.get('components')):
                            raise ValueError('Each candidate needs explicit method.family and method.components; '
                                             'add metadata to the same proposed methods, do not regenerate directions.')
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
                    response_metadata=response_metadata,
                )
                if attempt < 2:
                    previous_content = content
                    previous_reasoning = reasoning
                    if isinstance(exc, json.JSONDecodeError):
                        use_artifact_tool = True
                    correction = (
                        "\n\nYour previous JSON failed validation with this error:\n"
                        f"{exc}\nReturn a corrected JSON object only. Preserve the research question. "
                        "Correct the failed fields in the previous response using the current source context."
                    )
                    if response_model.__name__ == 'CodePlanArtifact':
                        correction += (
                            ' For FileEdit: create only absent files; replace requires non-empty exact old_text '
                            'and symbol=null; replace_symbol requires symbol and old_text=null.'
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
                response_metadata=response_metadata,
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
        response_metadata: dict | None = None,
    ) -> None:
        durations = self.__dict__.setdefault('artifact_duration_seconds', {})
        role = response_model.__name__
        durations[role] = max(durations.get(role, 0.0), active_monotonic()-started)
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
            "response_metadata": response_metadata,
        }
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._log_progress(call_id, response_model, "finished", error=error)

    def _log_coding_request(self, call_id: str, kwargs: dict, trace_name: str = 'coding_requests.jsonl') -> None:
        """Persist the actual projected request locally, redacting known credentials."""
        if self.log_path is None:
            return
        record = {"call_id": call_id, "at": datetime.now(UTC).isoformat(),
                  "request": kwargs, "note": "Known secrets are redacted; provider tokenization may differ."}
        serialized = json.dumps(record, ensure_ascii=False)
        secrets = [str(getattr(self.client, "api_key", "") or "")]
        secrets.extend(value for key, value in os.environ.items()
                       if any(term in key.upper() for term in ("KEY", "TOKEN", "SECRET", "PASSWORD")))
        for secret in secrets:
            if len(secret) >= 8:
                serialized = serialized.replace(json.dumps(secret, ensure_ascii=False)[1:-1], "[REDACTED]")
        serialized = re.sub(r"\bsk-[A-Za-z0-9_-]{12,}", "[REDACTED]", serialized)
        trace_path = self.log_path.with_name(trace_name)
        with trace_path.open("a", encoding="utf-8") as handle:
            handle.write(serialized + "\n")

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
