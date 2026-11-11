"""The flat baseline shares actual versioning, verification and execution."""
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from graphevolve.orchestrator import GraphEvolve
from graphevolve.schemas import CodePlanArtifact, FileEdit, TaskContract


def test_flat_agent_uses_shared_executor_and_preserves_unadopted_sources(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'benchmarks/finance_probe'))
    module = importlib.import_module('simple_agent_alpha158')
    monkeypatch.setattr(module, 'runtime_manifest', lambda *args: {})
    monkeypatch.setattr(GraphEvolve, '_state', lambda *a, **k: (_ for _ in ()).throw(AssertionError('graph decision read')))
    template = tmp_path / 'template'
    template.mkdir()
    (template / 'evaluate.py').write_text(
        "import json\nfrom pathlib import Path\njson.dump({'score':float(Path('prediction').read_text())},open('metrics.json','w'))\n",
        encoding='utf-8')
    contract = TaskContract(task_id='flat-toy', description='toy', workspace_template=str(template),
                            allowed_data_paths=[], run_command=[sys.executable, 'solution.py'],
                            evaluation_command=[sys.executable, 'evaluate.py'], metric_name='score',
                            required_outputs=['prediction'], editable_paths=['solution.py'],
                            protected_paths=['evaluate.py', 'metrics.json'])
    values = iter([.8, .7, .9])

    def plan(llm, workspace, contract, change, *args, **kwargs):
        value = next(values)
        path = workspace / 'solution.py'
        if value == .9:
            assert "0.7" in path.read_text()  # explicit non-best parent chosen below
        old = path.read_text() if path.exists() else ''
        return CodePlanArtifact(summary='write prediction', expected_test='prediction exists', edits=[
            FileEdit(path='solution.py', operation='replace' if old else 'create',
                     old_text=old if old else None,
                     new_text=f"open('prediction','w').write('{value}')\n", purpose='set test prediction')])

    monkeypatch.setattr(module, 'build_plan_with_tools', plan)

    class LLM:
        api_wait_seconds = 0
        calls = 0

        def complete(self, system, user, response_model):
            assert response_model is module.Decision
            self.calls += 1
            if self.calls > 1:
                assert 'Coding report (not metric evidence)' in user
            return module.Decision(question='predict a score', rationale='test branch inheritance',
                                   parent_iteration=2 if self.calls == 3 else None, estimated_seconds=1)

    args = SimpleNamespace(output=tmp_path/'output', prepared=template, state_dir=tmp_path/'state',
                           project_id='flat-test', model='fake', base_url='fake', api_key_env='FAKE',
                           cpu_affinity=None, reasoning_effort='low', budget_seconds=180,
                           equivalent_tokens_per_minute=30000, max_iterations=3, primary_metric='rank_ic')
    history = module.run(args, llm=LLM(), contract=contract)
    assert [row['metric'] for row in history] == [.8, .7, .9]
    assert [row['adopted'] for row in history] == [True, False, True]
    assert history[2]['parent_iteration'] == 2
    assert json.loads((args.output/'budget.json').read_text())['stop_reason'] == 'iteration_limit'
    assert json.loads((args.output/'budget.json').read_text())['tokens']['equivalent_tokens_per_minute'] == 30000
