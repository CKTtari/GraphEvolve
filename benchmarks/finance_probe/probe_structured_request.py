"""Replay a saved non-secret research prompt with and without JSON mode."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI

from graphevolve.llm import _api_key_from_project


def main():
    root = Path('cache/finance_probe')
    log = root / 'graph_state/.graphevolve/projects/finance-composite-1h-20261107-g5/llm_calls.jsonl'
    record = json.loads(log.read_text(encoding='utf8').splitlines()[0])

    def probe(json_mode):
        client = OpenAI(api_key=_api_key_from_project('GRAPHEVOLVE_LLM_API_KEY'),
                        base_url='https://yuzapi.fun/v1', timeout=90, max_retries=0)
        kwargs = {'model': 'deepseek-v4.1-flash', 'temperature': .2,
                  'messages': [{'role': 'system', 'content': record['system']},
                               {'role': 'user', 'content': record['user']}]}
        if json_mode:
            kwargs['response_format'] = {'type': 'json_object'}
        try:
            result = client.chat.completions.create(**kwargs)
            message = result.choices[0].message
            return {'json_mode': json_mode, 'model': result.model,
                    'finish_reason': result.choices[0].finish_reason,
                    'content': message.content, 'reasoning_chars': len(getattr(message, 'reasoning_content', '') or ''),
                    'usage': result.usage.model_dump() if result.usage else None}
        except Exception as exc:  # noqa: BLE001 - preserve independent probe outcomes
            return {'json_mode': json_mode, 'error_type': type(exc).__name__}

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(probe, (True, False)))
    (root / 'structured_request_probe.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf8')
    for result in results:
        print(json.dumps({k: (repr(v)[:150] if k == 'content' else v) for k, v in result.items()}))


if __name__ == '__main__':
    main()
