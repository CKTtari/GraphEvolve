"""Run the official AlphaMemo search with a visible, no-fallback API adapter."""

from __future__ import annotations

import ast
import json
import re
import sys
import time
from pathlib import Path

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cache" / "finance_probe" / "reference_alphamemo"))

from sspm import (
    cli,
    runner,
)
from sspm.generation.openai_compatible import SYSTEM_PROMPT, OpenAICompatibleGenerator

from graphevolve.llm import _api_key_from_project


class StrictGenerator(OpenAICompatibleGenerator):
    """Keep AlphaMemo's prompt and search, use SDK transport and never invent output."""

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
            started = time.monotonic()
            try:
                result = client.chat.completions.create(model=self.model, messages=messages,
                                                        temperature=self.temperature)
                text = result.choices[0].message.content or ""
                formula = self._extract_formula(text)
                if result.choices[0].finish_reason != "stop" or not formula or "$" not in formula:
                    raise ValueError("empty, truncated, or missing formula")
                ast.parse(re.sub(r"\$([A-Za-z_][A-Za-z_0-9]*)", r"\1", formula), mode="eval")
                print(json.dumps({"event": "llm_formula", "attempt": attempt,
                                  "seconds": round(time.monotonic() - started, 3),
                                  "formula": formula, "finish_reason": result.choices[0].finish_reason,
                                  "usage": result.usage.model_dump() if result.usage else None}), flush=True)
                return formula
            except (APIConnectionError, APITimeoutError, APIStatusError, ValueError, SyntaxError) as exc:
                if isinstance(exc, APIStatusError) and exc.status_code not in {408, 409, 425, 429, 500, 502, 503, 504}:
                    raise
                error = exc
                print(json.dumps({"event": "llm_retry", "attempt": attempt,
                                  "seconds": round(time.monotonic() - started, 3),
                                  "error_type": type(exc).__name__,
                                  "status": getattr(exc, "status_code", None)}), flush=True)
                if attempt < self.max_retries:
                    time.sleep(self.retry_sleep * attempt)
        raise RuntimeError("AlphaMemo LLM generation failed; no fallback formula was used") from error


runner.OpenAICompatibleGenerator = StrictGenerator
if __name__ == "__main__":
    cli.main()
