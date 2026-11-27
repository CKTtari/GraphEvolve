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


@pytest.mark.parametrize('delay', [1, 120])
def test_independent_budget_does_not_charge_inflight_outage_wait(tmp_path, monkeypatch, delay):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'benchmarks/finance_probe'))
    from stream_budget import StreamBudget, api_wait_total

    clock, calls = [0.0], []
    monkeypatch.setattr(transport, 'active_monotonic', lambda: clock[0])
    monkeypatch.setattr('stream_budget.active_monotonic', lambda: clock[0])
    monkeypatch.setattr(transport.time, 'sleep', lambda _: pytest.fail('Independent budget retries are immediate'))
    llm = transport.OpenAICompatibleLLM.__new__(transport.OpenAICompatibleLLM)
    llm.model, llm.deadline, llm.log_path = 'test', None, tmp_path/'llm.jsonl'
    llm.api_wait_seconds, llm.request_timeout_seconds = 0.0, 300.0
    llm.token_budget = TokenBudget()
    budget = StreamBudget(0, llm.token_budget, 60, lambda: api_wait_total(llm), clock=lambda: clock[0])
    llm.research_clock = budget.research_clock
    llm.request_remaining_seconds = budget.remaining
    llm.request_output_tokens_remaining = lambda: budget.max_output_tokens-llm.token_budget.output_tokens

    def create(**kwargs):
        calls.append(kwargs)
        clock[0] += delay
        if len(calls) < 6:
            request = httpx.Request('POST', 'https://example.test')
            raise APIStatusError('temporary outage', response=httpx.Response(502, request=request), body=None)
        message = SimpleNamespace(content=json.dumps({'passed': True, 'decision': 'pass', 'summary': 'ok'}))
        usage = SimpleNamespace(model_dump=lambda **_: {'prompt_tokens': 100, 'completion_tokens': 10})
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason='stop')], usage=usage)

    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    assert llm.complete('rules', 'same changed code', ImplementationReviewArtifact).passed
    assert len(calls) == 6 and all(call == calls[0] for call in calls)
    assert llm.api_wait_seconds == delay*6
    assert budget.remaining() == 60
    assert budget.snapshot()['local_seconds'] == 0
    assert budget.snapshot()['wall_seconds'] == delay*6
    assert llm.coding_delivery_reserve_seconds == 60


@pytest.mark.parametrize('valid_tool_result', [True, False])
def test_prose_review_recovers_through_artifact_tool_without_bypassing_validation(tmp_path, valid_tool_result):
    requests = []
    usage = {'prompt_tokens': 100, 'completion_tokens': 10}

    def create(**kwargs):
        requests.append(kwargs)
        message = SimpleNamespace(content='The implementation needs review.',
                                  reasoning_content='Review rationale', tool_calls=[])
        if len(requests) > 1:
            payload = {'passed': False, 'decision': 'repair', 'summary': 'Fix the mask',
                       'issues': ['Synthetic rows enter the rank universe']} if valid_tool_result else {'summary': 'incomplete'}
            message.content = None
            message.tool_calls = [SimpleNamespace(function=SimpleNamespace(
                name='submit_artifact', arguments=json.dumps(payload)))]
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason='tool_calls')],
                               usage=SimpleNamespace(model_dump=lambda **_: usage))

    llm = transport.OpenAICompatibleLLM.__new__(transport.OpenAICompatibleLLM)
    llm.model, llm.deadline, llm.log_path = 'test', None, tmp_path/'calls.jsonl'
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    llm.token_budget = TokenBudget()
    if valid_tool_result:
        review = llm.complete('rules', 'exact changed code', ImplementationReviewArtifact)
        assert not review.passed and review.issues == ['Synthetic rows enter the rank universe']
        assert len(requests) == 2
    else:
        with pytest.raises(transport.LLMOutputValidationError):
            llm.complete('rules', 'exact changed code', ImplementationReviewArtifact)
        assert len(requests) == 3
    recovery = requests[1]
    assert 'response_format' not in recovery
    assert recovery['tool_choice']['function']['name'] == 'submit_artifact'
    assert recovery['messages'][:2] == requests[0]['messages']
    assert recovery['messages'][2]['reasoning_content'] == 'Review rationale'
    assert llm.token_budget.input_tokens == 100 * len(requests)
    assert llm.token_budget.output_tokens == 10 * len(requests)


def test_native_artifact_tool_delivers_without_schema_in_prompt(tmp_path):
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        message = SimpleNamespace(content=None, tool_calls=[SimpleNamespace(function=SimpleNamespace(
            name='submit_artifact', arguments=json.dumps(
                {'passed': True, 'decision': 'pass', 'summary': 'Changed lines satisfy the contract'})))])
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason='tool_calls')],
            usage=SimpleNamespace(model_dump=lambda **_: {'prompt_tokens': 100, 'completion_tokens': 20}))

    llm = transport.OpenAICompatibleLLM.__new__(transport.OpenAICompatibleLLM)
    llm.model, llm.deadline, llm.log_path = 'test', None, tmp_path/'tool.jsonl'
    llm.structured_output_mode = 'tool'
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    llm.token_budget = TokenBudget()
    assert llm.complete('stable rules', 'local changed lines', ImplementationReviewArtifact).passed
    assert len(requests) == 1
    request = requests[0]
    assert 'response_format' not in request
    assert request['tool_choice']['function']['name'] == 'submit_artifact'
    assert request['tools'][0]['function']['parameters'] == ImplementationReviewArtifact.model_json_schema()
    assert '"properties"' not in request['messages'][1]['content']
    assert 'local changed lines' in request['messages'][1]['content']
    assert llm.token_budget.output_tokens == 20


@pytest.mark.parametrize('serialize_inner', [False, True])
@pytest.mark.parametrize('action, selection_basis', [('stop', 'continuation'), ('experiment', 'exploratory')])
def test_artifact_envelope_retains_action_validation(tmp_path, action, selection_basis, serialize_inner):
    from graphevolve.research_actions import ResearchActionWithoutRemeasurement

    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        payload = {'artifact': {'action': action, 'reason': 'Archived reply shape',
                                'selection_basis': selection_basis}}
        if action == 'experiment':
            payload['artifact']['candidate_id'] = 'existing-candidate'
        if serialize_inner:
            payload['artifact'] = json.dumps(payload['artifact'])
        message = SimpleNamespace(content=None, tool_calls=[SimpleNamespace(function=SimpleNamespace(
            name='submit_artifact', arguments=json.dumps(payload)))])
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason='stop')], usage=None)

    llm = transport.OpenAICompatibleLLM.__new__(transport.OpenAICompatibleLLM)
    llm.model, llm.deadline, llm.log_path = 'test', None, tmp_path/'calls.jsonl'
    llm.structured_output_mode = 'tool'
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    if action == 'stop':
        assert llm.complete('rules', 'review checkpoint', ResearchActionWithoutRemeasurement).action == 'stop'
        assert len(requests) == 1
    else:
        with pytest.raises(transport.LLMOutputValidationError, match='selection_basis describes deployment'):
            llm.complete('rules', 'review checkpoint', ResearchActionWithoutRemeasurement)
        assert len(requests) == 3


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


def test_forbidden_provider_gate_waits_and_is_interruptible(tmp_path, monkeypatch):
    request = httpx.Request('POST', 'https://example.test')
    calls = []

    def forbidden():
        calls.append(1)
        raise APIStatusError('access denied', response=httpx.Response(403, request=request), body=None)

    monkeypatch.setattr(transport.time, 'sleep', lambda _: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        transport.request_with_balance_wait(forbidden, status_path=tmp_path/'forbidden.json')
    assert len(calls) == 1
    assert json.loads((tmp_path/'forbidden.json').read_text())['state'] == 'interrupted'

    def cancelled(_):
        raise KeyboardInterrupt

    monkeypatch.setattr(transport.time, 'sleep', cancelled)

    def billing():
        raise APIStatusError('insufficient balance', response=httpx.Response(403, request=request), body=None)

    with pytest.raises(KeyboardInterrupt):
        transport.request_with_balance_wait(billing, status_path=tmp_path/'api_status.json')
    assert json.loads((tmp_path/'api_status.json').read_text())['state'] == 'interrupted'


def test_alphamemo_immediate_retries_keep_native_request_and_reuse_client(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1]/'benchmarks/finance_probe/run_alphamemo_strict.py'
    spec = importlib.util.spec_from_file_location('strict_wait_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    clock, calls, clients = [0.0], [], []
    monkeypatch.setattr(transport, 'active_monotonic', lambda: clock[0])
    monkeypatch.setattr(module, 'active_monotonic', lambda: clock[0])
    monkeypatch.setattr(transport.time, 'sleep', lambda _: pytest.fail('AlphaMemo must retry without sleeping'))
    request = httpx.Request('POST', 'https://example.test')

    def create(**kwargs):
        calls.append(kwargs)
        clock[0] += 2
        if len(calls) <= 5:
            failure = len(calls)
            if failure == 1:
                raise APITimeoutError(request=request)
            if failure == 2:
                raise APIConnectionError(request=request)
            code = {3: 502, 4: 429, 5: 403}[failure]
            raise APIStatusError('insufficient balance' if code == 403 else 'temporary outage',
                                 response=httpx.Response(code, request=request), body=None)
        message = SimpleNamespace(content='$close', reasoning_content=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason='stop')],
                               usage=SimpleNamespace(model_dump=lambda: {'prompt_tokens': 100, 'completion_tokens': 10}))

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    def make_client(**kwargs):
        clients.append(kwargs)
        return client
    monkeypatch.setattr(module, 'OpenAI', make_client)
    monkeypatch.setattr(module, '_api_key_from_project', lambda _: 'test-only')
    generator = module.StrictGenerator('deepseek-v4-flash', 'https://example.test', 'TEST_KEY', max_retries=1)
    generator.trace_path = tmp_path/'llm_calls.jsonl'
    generator._build_user_prompt = lambda _: 'frozen native candidate request'
    assert generator.generate(SimpleNamespace()) == '$close'
    assert len(calls) == 6 and all(c == calls[0] for c in calls)
    assert calls[0]['max_tokens'] == 180
    assert calls[0]['extra_body'] == {'reasoning_effort': 'none'}
    assert generator.api_wait_seconds == 12
    assert generator.token_budget.input_tokens == 100
    assert generator.generate(SimpleNamespace()) == '$close'
    assert len(clients) == 1 and clients[0]['max_retries'] == 0
    assert generator.api_wait_seconds == 14
    assert generator.token_budget.input_tokens == 200
    events = [json.loads(line) for line in generator.trace_path.read_text().splitlines()]
    assert all('at' in event for event in events)
    assert all(event['elapsed_seconds'] > 0 for event in events if event['event'] == 'response')


@pytest.mark.parametrize('empty_responses', [0, 5])
def test_alphamemo_formula_repair_retries_immediately_and_counts_both_responses(monkeypatch, empty_responses):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root/'benchmarks/finance_probe'))
    import run_alphamemo_strict as module

    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        content = (' ' if len(calls) <= empty_responses else '$close') if empty_responses else ('$close(' if len(calls) == 1 else '$close')
        message = SimpleNamespace(content=content, reasoning_content=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason='stop')],
                               usage=SimpleNamespace(model_dump=lambda: {'prompt_tokens': 100, 'completion_tokens': 10}))
    monkeypatch.setattr(transport.time, 'sleep', lambda _: pytest.fail('Formula repair must not sleep'))
    monkeypatch.setattr(module, '_api_key_from_project', lambda _: 'test-only')
    monkeypatch.setattr(module, 'OpenAI', lambda **_: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    generator = module.StrictGenerator('deepseek-v4-flash', 'https://example.test', 'TEST_KEY', max_retries=2)
    generator._build_user_prompt = lambda _: 'same native request'
    assert generator.generate(SimpleNamespace()) == '$close'
    expected = empty_responses + 1 if empty_responses else 2
    assert len(calls) == expected
    assert calls[0]['max_tokens'] == 180
    assert calls[0]['extra_body'] == {'reasoning_effort': 'none'}
    assert calls[1]['messages'][:2] == calls[0]['messages'][:2]
    assert generator.token_budget.input_tokens == expected * 100
    assert generator.token_budget.output_tokens == expected * 10


def test_alphamemo_truncated_formula_increases_output_room_without_changing_native_request(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root/'benchmarks/finance_probe'))
    import run_alphamemo_strict as module
    calls = []
    def create(**kwargs):
        calls.append({**kwargs, 'messages': [dict(x) for x in kwargs['messages']]})
        first = len(calls) == 1
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content='CsRank($close' if first else 'CsRank($close)', reasoning_content=None),
            finish_reason='length' if first else 'stop')],
            usage=SimpleNamespace(model_dump=lambda: {'prompt_tokens': 100, 'completion_tokens': 180 if first else 10}))
    monkeypatch.setattr(module, '_api_key_from_project', lambda _: 'test-only')
    monkeypatch.setattr(module, 'OpenAI', lambda **_: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    generator = module.StrictGenerator('deepseek-v4-flash', 'https://example.test', 'TEST_KEY', max_retries=2)
    generator._build_user_prompt = lambda _: 'same native parent and edit'
    assert generator.generate(SimpleNamespace()) == 'CsRank($close)'
    assert [c['max_tokens'] for c in calls] == [180, 360]
    assert calls[0]['messages'][:2] == calls[1]['messages'][:2]
    assert len(calls[1]['messages']) == 3 and 'cut off' in calls[1]['messages'][2]['content']
    assert generator.token_budget.output_tokens == 190


def test_alphamemo_expression_normalization_does_not_complete_truncated_or_change_inner_code(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root/'benchmarks/finance_probe'))
    from run_alphamemo_strict import parse_formula_expression
    assert parse_formula_expression('CsRank(Div($close,$open))))') == 'CsRank(Div($close,$open))'
    for malformed in ('CsRank(Div($close,$open)', 'CsRank($close)) + Div($close,$open)', 'CsRank($close) malicious'):
        with pytest.raises(SyntaxError):
            parse_formula_expression(malformed)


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
