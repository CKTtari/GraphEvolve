"""Run the official AlphaMemo search with a visible, no-fallback API adapter."""

from __future__ import annotations

import ast
import json
import re
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cache" / "finance_probe" / "reference_alphamemo"))

from sspm import (
    cli,
    runner,
)
from sspm.generation.openai_compatible import SYSTEM_PROMPT, OpenAICompatibleGenerator

from graphevolve.budget import TokenBudget
from graphevolve.clock import active_monotonic
from graphevolve.llm import _api_key_from_project, request_with_balance_wait


def request_with_timeout_recovery(create, *, status_path=None, check_budget=None, check_each_retry=False):
    """Transport timeouts do not consume native formula-format retries."""
    retries = 0
    if check_budget:
        check_budget()
    while True:
        if check_each_retry and check_budget:
            check_budget()
        try:
            result = create()
        except APITimeoutError:
            retries += 1
            if status_path:
                row = {'state': 'waiting_for_service', 'failure_kind': 'read_timeout',
                       'transport_retries': retries, 'usage': None, 'retry_seconds': 0}
                status_path.write_text(json.dumps(row), encoding='utf8')
                with status_path.with_suffix('.timeouts.jsonl').open('a', encoding='utf8') as handle:
                    handle.write(json.dumps(row)+'\n')
            continue
        if retries and status_path:
            status_path.write_text(json.dumps({'state': 'ready', 'transport_retries': retries}), encoding='utf8')
        return result


class FormulaGenerationError(RuntimeError):
    """One proposed edit has no parseable output, not a failed search session."""


def parse_formula_expression(formula):
    """Drop only a suffix of unmatched closing parentheses, never invent an expression."""
    python = re.sub(r'\$([A-Za-z_][A-Za-z_0-9]*)', r'_\1', formula)
    try:
        ast.parse(python, mode='eval')
    except SyntaxError as exc:
        position = (exc.offset or 0)-1
        if (exc.msg != "unmatched ')'" or position < 0
                or python[position:].strip(') \t\r\n')):
            raise
        # The complete expression before the extraneous suffix must parse on
        # its own. This cannot close a truncated expression or change operators.
        ast.parse(python[:position], mode='eval')
        return formula[:position].rstrip()
    return formula


class StrictGenerator(OpenAICompatibleGenerator):
    """Keep AlphaMemo's prompt and search, use SDK transport and never invent output."""

    def _trace(self, record, secret):
        path = getattr(self, 'trace_path', None)
        if path is not None:
            serialized = json.dumps({'at': datetime.now(UTC).isoformat(), **record},
                                    ensure_ascii=False).replace(secret, '[REDACTED]')
            with Path(path).open('a', encoding='utf8') as handle:
                handle.write(serialized+'\n')

    def generate(self, request):
        api_key = _api_key_from_project(self.api_key_env)
        if not api_key:
            raise RuntimeError(f"missing API key: {self.api_key_env}")
        client = getattr(self, '_sdk_client', None)
        if client is None:
            client = self._sdk_client = OpenAI(api_key=api_key, base_url=self.base_url,
                                              timeout=self.timeout, max_retries=0)
        task_context = getattr(self, 'task_context', '')
        system_prompt = SYSTEM_PROMPT + ('\n\n' + task_context if task_context else '')
        messages = [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": self._build_user_prompt(request)}]
        error = None
        attempt = 0
        format_failures = 0
        output_limit = int(self.max_tokens)
        while format_failures < self.max_retries:
            attempt += 1
            check_budget = getattr(self, 'check_resource_budget', None)
            if check_budget:
                check_budget()
            remaining_output = getattr(self, 'request_output_tokens_remaining', None)
            request_limit = min(output_limit, max(1, remaining_output())) if callable(remaining_output) else output_limit
            started = active_monotonic()
            call_id = uuid.uuid4().hex
            self._trace({'call_id': call_id, 'event': 'request', 'attempt': attempt,
                         'model': self.model, 'messages': messages,
                         'temperature': self.temperature, 'timeout': self.timeout,
                         'reasoning_effort': getattr(self, 'reasoning_effort', None),
                         'effective_reasoning_effort': (getattr(self, 'reasoning_effort', None)
                             or ('none' if 'deepseek-v4' in self.model.lower() else None)),
                         'native_max_output_tokens': int(self.max_tokens),
                         'request_max_output_tokens': request_limit,
                         'retry_policy': 'immediate_no_backoff'}, api_key)
            text = ''
            try:
                api_started = active_monotonic()
                self.inflight_api_started = api_started
                try:
                    options = {}
                    effort = getattr(self, 'reasoning_effort', None)
                    if effort:
                        options['reasoning_effort'] = effort
                    elif 'deepseek-v4' in self.model.lower():
                        # AlphaMemo's native generator asks for one short formula;
                        # unbounded default reasoning was consuming its output budget.
                        options['extra_body'] = {'reasoning_effort': 'none'}
                    wall_remaining = getattr(self, 'request_remaining_seconds', None)
                    trace_path = getattr(self, 'trace_path', None)
                    status_path = Path(trace_path).with_name('api_status.json') if trace_path else None
                    result = request_with_timeout_recovery(
                        lambda options=options, status_path=status_path, wall_remaining=wall_remaining,
                               check_budget=check_budget, request_limit=request_limit: request_with_balance_wait(
                            lambda options=options, request_limit=request_limit: client.chat.completions.create(
                                model=self.model, messages=messages, temperature=self.temperature,
                                timeout=self.timeout,
                                max_tokens=request_limit,
                                **options),
                            status_path=status_path, retry_seconds=0,
                            check_budget=check_budget if callable(wall_remaining) else None),
                        status_path=status_path, check_budget=check_budget,
                        check_each_retry=callable(wall_remaining))
                finally:
                    self.api_wait_seconds = getattr(self, "api_wait_seconds", 0.0) + active_monotonic() - api_started
                    self.inflight_api_started = None
                text = result.choices[0].message.content or ""
                self._trace({'call_id': call_id, 'event': 'response', 'content': text,
                             'elapsed_seconds': active_monotonic() - started,
                             'finish_reason': result.choices[0].finish_reason,
                             'reasoning_content_characters': len(getattr(result.choices[0].message, 'reasoning_content', '') or ''),
                             'usage': result.usage.model_dump() if result.usage else None}, api_key)
                if getattr(self, 'token_budget', None) is None:
                    self.token_budget = TokenBudget()
                self.token_budget.record(result.usage.model_dump() if result.usage else {})
                formula = self._extract_formula(text)
                # Model prose can precede a valid formula. Inspect response lines
                # before spending another request on the same malformed extraction.
                for line in [formula, *text.splitlines()]:
                    candidate = line.strip().strip('`').strip()
                    if '$' not in candidate:
                        continue
                    try:
                        normalized = parse_formula_expression(candidate)
                    except SyntaxError:
                        continue
                    formula = normalized
                    if normalized != candidate:
                        self._trace({'call_id': call_id, 'event': 'formula_syntax_normalized',
                                     'normalization': 'removed_unmatched_closing_parentheses_suffix',
                                     'original': candidate, 'formula': formula}, api_key)
                    break
                if result.choices[0].finish_reason != "stop" or not formula or "$" not in formula:
                    raise ValueError("empty, truncated, or missing formula")
                formula = parse_formula_expression(formula)
                print(json.dumps({"event": "llm_formula", "attempt": attempt,
                                  "seconds": round(active_monotonic() - started, 3),
                                  "formula": formula, "finish_reason": result.choices[0].finish_reason,
                                  "usage": result.usage.model_dump() if result.usage else None}), flush=True)
                return formula
            except (APIConnectionError, APITimeoutError, APIStatusError, ValueError, SyntaxError) as exc:
                self._trace({'call_id': call_id, 'event': 'error', 'error_type': type(exc).__name__,
                             'elapsed_seconds': active_monotonic() - started,
                             'status': getattr(exc, 'status_code', None)}, api_key)
                gateway_truncation = (isinstance(exc, APIStatusError) and exc.status_code == 400
                                      and 'unexpected EOF' in str(exc) and '11101' in str(exc))
                if (isinstance(exc, APIStatusError) and not gateway_truncation
                        and exc.status_code not in {408, 409, 425, 429, 500, 502, 503, 504}):
                    raise
                error = exc
                # A provider can return finish_reason=stop with whitespace and
                # no usage. That is no model answer, not a rejected formula.
                # Preserve the native request and let the shared budget guard
                # govern recovery instead of exhausting formula-repair slots.
                empty_completion = isinstance(exc, ValueError) and not text.strip()
                if not empty_completion:
                    format_failures += 1
                print(json.dumps({"event": "llm_retry", "attempt": attempt,
                                  "seconds": round(active_monotonic() - started, 3),
                                  "error_type": type(exc).__name__,
                                  "status": getattr(exc, "status_code", None),
                                  "reason": str(exc)[:300] if isinstance(exc, (ValueError, SyntaxError)) else None}), flush=True)
                if isinstance(exc, (ValueError, SyntaxError)) and text.strip():
                    if result.choices[0].finish_reason == 'length':
                        output_limit = min(2048, max(output_limit*2, 360))
                        feedback = ('The previous formula was cut off by the output token limit. '
                                    'The next request allows more output. Return a complete formula preserving '
                                    'the requested parent edit; no explanation or code fence.')
                    else:
                        feedback = (f'The previous formula was invalid: {type(exc).__name__}: {str(exc)[:180]}. '
                                    f'Previous formula: {formula[:1600]}\n'
                                    'Correct that expression and return only one valid formula line.')
                    # Keep one actionable diagnostic, not an accumulating list of
                    # identical retry prompts disconnected from the failed output.
                    messages[:] = messages[:2] + [{"role": "user", "content": feedback}]
        raise FormulaGenerationError("AlphaMemo edit generation failed; no fallback formula was used") from error


runner.OpenAICompatibleGenerator = StrictGenerator
if __name__ == "__main__":
    cli.main()
