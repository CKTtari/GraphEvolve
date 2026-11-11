"""Check whether task reasoning and artifact formatting fail independently."""
import json
from pathlib import Path

from openai import OpenAI

from graphevolve.llm import _api_key_from_project, _json_object
from graphevolve.schemas import HypothesisArtifact


def main():
    root = Path('cache/finance_probe')
    log = root / 'graph_state/.graphevolve/projects/finance-composite-1h-20261107-g5/llm_calls.jsonl'
    record = json.loads(log.read_text(encoding='utf8').splitlines()[0])
    context = record['user'][record['user'].index('{"contract"'):]
    client = OpenAI(api_key=_api_key_from_project('GRAPHEVOLVE_LLM_API_KEY'),
                    base_url='https://yuzapi.fun/v1', timeout=90, max_retries=0)
    response = client.chat.completions.create(model='deepseek-v4.1-flash',
        messages=[{'role': 'system', 'content': 'Return a JSON research hypothesis.'},
                  {'role': 'user', 'content': 'Propose one initial testable hypothesis.\n' + context}])
    proposal = response.choices[0].message.content or ''
    result = {'proposal': proposal, 'generation_usage': response.usage.model_dump() if response.usage else None}
    if proposal.strip():
        formatted = client.chat.completions.create(model='deepseek-v4.1-flash',
            messages=[{'role': 'system', 'content': 'Convert the supplied research proposal to the requested JSON schema. Preserve the method and comparison. Do not invent new requirements.'},
                      {'role': 'user', 'content': json.dumps(HypothesisArtifact.model_json_schema()) + '\nProposal:\n' + proposal}])
        answer = formatted.choices[0].message.content or ''
        result.update(answer=answer, formatting_usage=formatted.usage.model_dump() if formatted.usage else None)
        try:
            HypothesisArtifact.model_validate_json(_json_object(answer))
            result['valid'] = True
        except ValueError:
            result['valid'] = False
    (root / 'hypothesis_format_probe.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps({key: value for key, value in result.items() if key not in ('proposal', 'answer')}), flush=True)


if __name__ == '__main__':
    main()
