import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from openai import APIConnectionError, APIStatusError, APITimeoutError

import graphevolve.llm as transport
from graphevolve.budget import TokenBudget
from graphevolve.schemas import (
    CandidateProposalArtifact,
    ImplementationReviewArtifact,
    TaskContract,
)


@pytest.mark.parametrize('coding', [False, True])
@pytest.mark.parametrize('http_status', [403, 502, None])
def test_balance_wait_preserves_request_and_excludes_wait_from_budget(tmp_path, monkeypatch, coding, http_status):
    clock = [0.0]
    monkeypatch.setattr(transport, 'active_monotonic', lambda: clock[0])
    monkeypatch.setattr(transport.time, 'sleep', lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    calls = []
    usage = {'prompt_tokens': 100, 'completion_tokens': 10}
    request = httpx.Request('POST', 'https://example.test')

    def create(**kwargs):
        calls.append(kwargs)
        clock[0] += 2
        if len(calls) <= 5:  # More than the ordinary three transient retries.
            if http_status is None:
                raise APIConnectionError(request=request)
            raise APIStatusError('insufficient balance' if http_status == 403 else 'temporary outage',
                                 response=httpx.Response(http_status, request=request),
                                 body={'error': {'type': 'billing_error'}})
        text = json.dumps({'passed': True, 'decision': 'pass', 'summary': 'ok'})
        message = SimpleNamespace(content=text, tool_calls=[], model_dump=lambda **_: {'role': 'assistant'})
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason='stop')],
                               usage=SimpleNamespace(model_dump=lambda **_: usage))

    llm = transport.OpenAICompatibleLLM.__new__(transport.OpenAICompatibleLLM)
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    llm.model, llm.deadline, llm.log_path = 'test', None, tmp_path/'llm_calls.jsonl'
    llm.api_wait_seconds, llm.request_timeout_seconds = 0.0, 30.0
    llm.reasoning_effort_by_role = {}
    llm.resource_started, llm.resource_limit_seconds = 0.0, 30
    llm.token_budget = TokenBudget()
    if coding:
        assert llm.coding_tool_turn([{'role': 'user', 'content': 'unchanged'}], []) == {'role': 'assistant'}
    else:
        assert llm.complete('rules', 'unchanged', ImplementationReviewArtifact).passed
    assert len(calls) == 6 and all(call == calls[0] for call in calls)
    assert llm.api_wait_seconds == 312  # Six calls and five 60-second billing waits.
    assert clock[0] - llm.resource_started - llm.api_wait_seconds == 0
    assert llm.token_budget.input_tokens == 100 and llm.token_budget.output_tokens == 10
    llm._check_resource_budget()
    states = [json.loads(s)['state'] for s in (tmp_path/'api_status.events.jsonl').read_text().splitlines()]
    assert states == [('waiting_for_balance' if http_status == 403 else 'waiting_for_service')] * 5 + ['ready']
    status = json.loads((tmp_path/'api_status.json').read_text())
    assert status['http_status'] == http_status
    if http_status is None:
        assert status['failure_kind'] == 'connection_error'


def test_explicit_request_timeout_retains_existing_recovery_policy(monkeypatch):
    def no_outage_wait(_):
        pytest.fail('Request timeouts must use the caller timeout policy')

    monkeypatch.setattr(transport.time, 'sleep', no_outage_wait)

    def timed_out():
        raise APITimeoutError(request=httpx.Request('POST', 'https://example.test'))

    with pytest.raises(APITimeoutError):
        transport.request_with_balance_wait(timed_out)


def test_ordinary_forbidden_is_not_hidden_and_balance_wait_is_interruptible(tmp_path, monkeypatch):
    request = httpx.Request('POST', 'https://example.test')
    calls = []

    def forbidden():
        calls.append(1)
        raise APIStatusError('access denied', response=httpx.Response(403, request=request), body=None)

    with pytest.raises(APIStatusError):
        transport.request_with_balance_wait(forbidden)
    assert len(calls) == 1

    def cancelled(_):
        raise KeyboardInterrupt

    monkeypatch.setattr(transport.time, 'sleep', cancelled)

    def billing():
        raise APIStatusError('insufficient balance', response=httpx.Response(403, request=request), body=None)

    with pytest.raises(KeyboardInterrupt):
        transport.request_with_balance_wait(billing, status_path=tmp_path/'api_status.json')
    assert json.loads((tmp_path/'api_status.json').read_text())['state'] == 'interrupted'


def test_alphamemo_balance_wait_keeps_native_candidate_request(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1]/'benchmarks/finance_probe/run_alphamemo_strict.py'
    spec = importlib.util.spec_from_file_location('strict_wait_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    clock, calls = [0.0], []
    monkeypatch.setattr(transport, 'active_monotonic', lambda: clock[0])
    monkeypatch.setattr(module, 'active_monotonic', lambda: clock[0])
    monkeypatch.setattr(transport.time, 'sleep', lambda seconds: clock.__setitem__(0, clock[0]+seconds))
    request = httpx.Request('POST', 'https://example.test')

    def create(**kwargs):
        calls.append(kwargs)
        clock[0] += 2
        if len(calls) <= 5:
            raise APIStatusError('insufficient balance', response=httpx.Response(403, request=request), body=None)
        message = SimpleNamespace(content='$close', reasoning_content=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason='stop')],
                               usage=SimpleNamespace(model_dump=lambda: {'prompt_tokens': 100, 'completion_tokens': 10}))

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(module, 'OpenAI', lambda **_: client)
    monkeypatch.setattr(module, '_api_key_from_project', lambda _: 'test-only')
    generator = module.StrictGenerator('test', 'https://example.test', 'TEST_KEY', max_retries=1)
    generator.trace_path = tmp_path/'llm_calls.jsonl'
    generator._build_user_prompt = lambda _: 'frozen native candidate request'
    assert generator.generate(SimpleNamespace()) == '$close'
    assert len(calls) == 6 and all(c == calls[0] for c in calls)
    assert generator.api_wait_seconds == 312
    assert generator.token_budget.input_tokens == 100


def test_new_candidate_metadata_is_required_and_repaired_without_forcing_other_methods(tmp_path, monkeypatch):
    schema = transport._generation_schema(CandidateProposalArtifact)
    assert 'method' in schema['$defs']['ChangeRequestArtifact']['required']
    assert 'method' not in CandidateProposalArtifact.model_json_schema()['$defs']['ChangeRequestArtifact']['required']
    monkeypatch.setenv('LOCAL_TEST_KEY', 'test-only')
    llm = transport.OpenAICompatibleLLM('test', 'LOCAL_TEST_KEY', 'https://example.test', tmp_path/'calls.jsonl')
    candidate = {'title': 'same direction', 'mutation_class': 'implementation',
                 'research_question': 'same question', 'rationale': 'same reason'}
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        current = dict(candidate)
        if len(calls) > 1:
            current['method'] = {'family': 'linear', 'components': {'model': 'ridge'}, 'changed_factors': ['model']}
        content = json.dumps({'candidates': [current]})
        message = SimpleNamespace(content=content, reasoning_content=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason='stop')], usage=None)

    monkeypatch.setattr(llm.client.chat.completions, 'create', create)
    result = llm.complete('rules', 'same task', CandidateProposalArtifact)
    assert len(calls) == 2 and result.candidates[0].title == candidate['title']
    assert calls[1]['messages'][:2] == calls[0]['messages']
    assert 'do not regenerate directions' in calls[1]['messages'][-1]['content']
    contract = TaskContract(task_id='t', description='t', workspace_template=str(tmp_path),
                            allowed_data_paths=[], run_command=['python', 'solution.py'], metric_name='score')
    context = contract.llm_context()
    assert 'timeout_seconds' not in context and context['execution_policy']['hard_timeout_seconds'] is None
