import pytest

from graphevolve.budget import TokenBudget


def test_token_budget_charges_cache_and_output_without_double_counting_reasoning():
    budget = TokenBudget()
    budget.record({'prompt_tokens': 10000, 'prompt_tokens_details': {'cached_tokens': 5000},
                   'completion_tokens': 1000, 'completion_tokens_details': {'reasoning_tokens': 900}})
    assert budget.equivalent_tokens == 8500
    assert budget.seconds == 51
    budget.record({'prompt_tokens': 1000, 'prompt_tokens_details': None, 'completion_tokens': 0})
    assert budget.seconds == 57


def test_token_budget_requires_positive_exchange_rate():
    with pytest.raises(ValueError):
        TokenBudget(0)
