"""Inspect a locally captured coding request without printing its contents."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="project directory containing coding_requests.jsonl")
    parser.add_argument("--call-id", default=None, help="default: last captured request")
    args = parser.parse_args()
    import tiktoken

    encoding = tiktoken.get_encoding("cl100k_base")
    traces = [json.loads(line) for line in (args.project / "coding_requests.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    selected = next((r for r in reversed(traces) if not args.call_id or r["call_id"] == args.call_id), None)
    if selected is None:
        raise ValueError("coding request not found")
    call = next((json.loads(line) for line in (args.project / "llm_calls.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip() and json.loads(line)["call_id"] == selected["call_id"]), {})
    categories = defaultdict(int)
    for message in selected["request"]["messages"]:
        role = message.get("role", "unknown")
        for key, value in message.items():
            category = f"{role}.{key}"
            categories[category] += len(encoding.encode(json.dumps(value, ensure_ascii=False),
                                                       disallowed_special=()))
    categories["tool_schemas"] += len(encoding.encode(
        json.dumps(selected["request"].get("tools", []), ensure_ascii=False), disallowed_special=()))
    print(json.dumps({"call_id": selected["call_id"], "at": selected["at"],
                      "provider_usage": call.get("usage"),
                      "approx_tokens_cl100k_by_block": dict(categories),
                      "note": "Estimates use cl100k_base and redacted captured messages; provider tokenizer, "
                              "message framing and secrets redaction may differ."}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
