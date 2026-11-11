"""Explicit token resource accounting, independent of provider latency."""
from dataclasses import dataclass


@dataclass
class TokenBudget:
    equivalent_tokens_per_minute: float = 10000
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0

    def __post_init__(self):
        if self.equivalent_tokens_per_minute <= 0:
            raise ValueError('equivalent_tokens_per_minute must be positive')

    def record(self, usage: dict | None) -> None:
        if not usage:
            return
        incoming = int(usage.get('prompt_tokens') or 0)
        details = usage.get('prompt_tokens_details') or {}
        cached = min(incoming, int(details.get('cached_tokens') or 0))
        self.input_tokens += incoming
        self.cached_tokens += cached
        self.output_tokens += int(usage.get('completion_tokens') or 0)

    @property
    def equivalent_tokens(self) -> float:
        return self.input_tokens - self.cached_tokens + .1 * self.cached_tokens + 3 * self.output_tokens

    @property
    def seconds(self) -> float:
        return 60 * self.equivalent_tokens / self.equivalent_tokens_per_minute

    def snapshot(self) -> dict:
        return {**vars(self), 'equivalent_tokens': self.equivalent_tokens, 'equivalent_seconds': self.seconds}
