"""Independent local-compute and token limits, insensitive to API latency."""
import time
from contextlib import contextmanager
from statistics import median

from graphevolve.clock import active_monotonic

PROTOCOL = 'research_local_activity_and_token_caps_full_stream_v3'
# A paced review must be able to complete a structured reasoning response.
# The threshold applies to released allowance, never to the full token cap.
MIN_RELEASED_OUTPUT_TOKENS = 8192


def api_wait_total(provider):
    committed = float(getattr(provider, 'api_wait_seconds', 0))
    pending = getattr(provider, 'inflight_api_started', None)
    return committed + (max(0, active_monotonic()-pending) if pending is not None else 0)


class StreamBudget:
    def __init__(self, started, tokens, limit_seconds, api_seconds, clock=time.monotonic,
                 max_input_tokens=3000000, max_output_tokens=250000, evaluation_limit_seconds=3600):
        self.started, self.tokens, self.limit = started, tokens, limit_seconds
        self.api_seconds, self.clock = api_seconds, clock
        self.evaluation_seconds = 0.0
        self.evaluation_limit_seconds = evaluation_limit_seconds
        self.prediction_costs = []
        self.prediction_forecast_seconds = 0.0
        self.max_input_tokens, self.max_output_tokens = max_input_tokens, max_output_tokens
        self.research_release_fraction = 1.0
        self.active_clock = active_monotonic if clock is time.monotonic else clock
        self.active_started = self.active_clock() - (clock() - started)

    def release_research_allowance(self, matured_dates, total_dates):
        """Keep half for later evidence; unused allowances carry forward."""
        self.research_release_fraction = 0.5 + 0.5 * min(1.0, matured_dates / total_dates)

    def reserve_for_predictions(self, remaining_dates):
        if self.prediction_costs:
            # One allocation/scheduling outlier is not the cost of every future
            # day. A rolling median still follows a sustained workload increase.
            recent = self.prediction_costs[-20:]
            center = median(recent)
            spread = median(abs(cost-center) for cost in recent)
            forecast = (center+spread) * remaining_dates + 60
            self.prediction_forecast_seconds = forecast

    def local_elapsed(self):
        return max(0, self.active_clock()-self.active_started-self.api_seconds())

    def research_elapsed(self):
        return max(0.0, self.local_elapsed()-self.evaluation_seconds)

    def research_clock(self):
        return self.active_clock()-self.api_seconds()-self.evaluation_seconds

    @contextmanager
    def evaluation(self, *, prediction=False):
        """Only inference, fixed scoring and label settlement; never training/search."""
        began = self.active_clock()
        try:
            yield
        finally:
            elapsed = max(0.0, self.active_clock() - began)
            self.evaluation_seconds += elapsed
            if prediction:
                self.prediction_costs.append(elapsed)

    def snapshot(self):
        api = self.api_seconds()
        elapsed = max(0.0, self.clock() - self.started)
        active = max(0.0, self.active_clock() - self.active_started)
        local = max(0.0, active - api)
        research = max(0.0, local - self.evaluation_seconds)
        return {'protocol': PROTOCOL, 'budget_scope': 'research_local_activity',
                'local_seconds': local,
                'research_local_seconds': research,
                'evaluation_local_seconds': self.evaluation_seconds,
                'api_wait_seconds': api, 'wall_seconds': elapsed,
                'suspended_seconds': max(0.0, elapsed-active),
                'tokens': self.tokens.snapshot(), 'elapsed_seconds': elapsed,
                'limit_seconds': self.limit,
                'research_cutoff_local_seconds': self.limit,
                'evaluation_reserve_seconds': 0.0,
                'prediction_cost_forecast_seconds': self.prediction_forecast_seconds,
                'evaluation_is_separately_reported': True,
                'evaluation_limit_seconds': self.evaluation_limit_seconds,
                'evaluation_remaining_seconds': self.evaluation_remaining(),
                'prediction_profile': {'observed_days': len(self.prediction_costs),
                    'recent_median_seconds': median(self.prediction_costs[-20:]) if self.prediction_costs else None,
                    'recent_max_seconds': max(self.prediction_costs[-20:]) if self.prediction_costs else None,
                    'forecast': '(recent_20_median_plus_median_absolute_deviation)_times_remaining_days_plus_60; advisory_only'},
                'input_token_limit': self.max_input_tokens, 'output_token_limit': self.max_output_tokens,
                'research_release_fraction': self.research_release_fraction,
                'research_budget_exhausted': self.remaining() == 0,
                'research_overrun_seconds': max(0, research-self.limit),
                'local_overrun_seconds': 0,
                'input_token_overrun': max(0, self.tokens.input_tokens-self.max_input_tokens),
                'output_token_overrun': max(0, self.tokens.output_tokens-self.max_output_tokens),
                'token_equivalent_used_for_stopping': False}

    def remaining(self):
        if self.tokens.input_tokens >= self.max_input_tokens or self.tokens.output_tokens >= self.max_output_tokens:
            return 0.0
        return max(0.0, self.limit-self.research_elapsed())

    def released_input_remaining(self):
        return max(0, int(self.max_input_tokens * self.research_release_fraction) - self.tokens.input_tokens)

    def released_output_remaining(self):
        return max(0, int(self.max_output_tokens * self.research_release_fraction) - self.tokens.output_tokens)

    def released_remaining(self):
        if (not self.released_input_remaining()
                or self.released_output_remaining() < MIN_RELEASED_OUTPUT_TOKENS):
            return 0.0
        return max(0.0, self.limit * self.research_release_fraction - self.research_elapsed())

    def evaluation_remaining(self):
        return max(0.0, self.evaluation_limit_seconds-self.evaluation_seconds)
