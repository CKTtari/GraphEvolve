"""Run the official AlphaMemo search with a visible, no-fallback API adapter."""

from __future__ import annotations

import ast
import json
import re
import sys
import time
import uuid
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


class StrictGenerator(OpenAICompatibleGenerator):
    """Keep AlphaMemo's prompt and search, use SDK transport and never invent output."""

    def _trace(self, record, secret):
        path = getattr(self, 'trace_path', None)
        if path is not None:
            serialized = json.dumps(record, ensure_ascii=False).replace(secret, '[REDACTED]')
            with Path(path).open('a', encoding='utf8') as handle:
                handle.write(serialized+'\n')

    def generate(self, request):
        api_key = _api_key_from_project(self.api_key_env)
        if not api_key:
            raise RuntimeError(f"missing API key: {self.api_key_env}")
        client = OpenAI(api_key=api_key, base_url=self.base_url,
                        timeout=self.timeout, max_retries=0)
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": self._build_user_prompt(request)}]
        error = None
        for attempt in range(1, self.max_retries + 1):
            check_budget = getattr(self, 'check_resource_budget', None)
            if check_budget:
                check_budget()
            started = time.monotonic()
            call_id = uuid.uuid4().hex
            self._trace({'call_id': call_id, 'event': 'request', 'attempt': attempt,
                         'model': self.model, 'messages': messages,
                         'temperature': self.temperature, 'timeout': self.timeout,
                         'reasoning_effort': getattr(self, 'reasoning_effort', None)}, api_key)
            text = ''
            try:
                api_started = active_monotonic()
                try:
                    options = {'reasoning_effort': self.reasoning_effort} if getattr(self, 'reasoning_effort', None) else {}
                    trace_path = getattr(self, 'trace_path', None)
                    result = request_with_balance_wait(
                        lambda options=options: client.chat.completions.create(model=self.model, messages=messages,
                                                               temperature=self.temperature, **options),
                        status_path=Path(trace_path).with_name('api_status.json') if trace_path else None,
                    )
                finally:
                    self.api_wait_seconds = getattr(self, "api_wait_seconds", 0.0) + active_monotonic() - api_started
                text = result.choices[0].message.content or ""
                self._trace({'call_id': call_id, 'event': 'response', 'content': text,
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
                        ast.parse(re.sub(r"\$([A-Za-z_][A-Za-z_0-9]*)", r"\1", candidate), mode="eval")
                    except SyntaxError:
                        continue
                    formula = candidate
                    break
                if result.choices[0].finish_reason != "stop" or not formula or "$" not in formula:
                    raise ValueError("empty, truncated, or missing formula")
                ast.parse(re.sub(r"\$([A-Za-z_][A-Za-z_0-9]*)", r"\1", formula), mode="eval")
                print(json.dumps({"event": "llm_formula", "attempt": attempt,
                                  "seconds": round(time.monotonic() - started, 3),
                                  "formula": formula, "finish_reason": result.choices[0].finish_reason,
                                  "usage": result.usage.model_dump() if result.usage else None}), flush=True)
                return formula
            except (APIConnectionError, APITimeoutError, APIStatusError, ValueError, SyntaxError) as exc:
                self._trace({'call_id': call_id, 'event': 'error', 'error_type': type(exc).__name__,
                             'status': getattr(exc, 'status_code', None)}, api_key)
                gateway_truncation = (isinstance(exc, APIStatusError) and exc.status_code == 400
                                      and 'unexpected EOF' in str(exc) and '11101' in str(exc))
                if (isinstance(exc, APIStatusError) and not gateway_truncation
                        and exc.status_code not in {408, 409, 425, 429, 500, 502, 503, 504}):
                    raise
                error = exc
                print(json.dumps({"event": "llm_retry", "attempt": attempt,
                                  "seconds": round(time.monotonic() - started, 3),
                                  "error_type": type(exc).__name__,
                                  "status": getattr(exc, "status_code", None),
                                  "reason": str(exc)[:300] if isinstance(exc, (ValueError, SyntaxError)) else None}), flush=True)
                if isinstance(exc, (ValueError, SyntaxError)) and text.strip():
                    messages.append({"role": "user", "content": (
                        "The previous response could not be parsed as one factor expression. "
                        "Return only a single valid formula line; no explanation or code fence."
                    )})
                if attempt < self.max_retries:
                    api_started = active_monotonic()
                    time.sleep(self.retry_sleep * attempt)
                    self.api_wait_seconds = getattr(self, "api_wait_seconds", 0.0) + active_monotonic() - api_started
        raise RuntimeError("AlphaMemo LLM generation failed; no fallback formula was used") from error


runner.OpenAICompatibleGenerator = StrictGenerator
if __name__ == "__main__":
    cli.main()
