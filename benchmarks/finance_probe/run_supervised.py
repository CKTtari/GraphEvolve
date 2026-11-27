"""Run a finance experiment and reconcile its status if the child exits early."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stdout", type=Path, required=True)
    parser.add_argument("--stderr", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a child command is required after --")

    args.stdout.parent.mkdir(parents=True, exist_ok=True)
    args.stderr.parent.mkdir(parents=True, exist_ok=True)
    with args.stdout.open("ab", buffering=0) as stdout, args.stderr.open("ab", buffering=0) as stderr:
        child = subprocess.Popen(command, stdout=stdout, stderr=stderr)
        supervisor_path = args.output.parent / (args.output.name + ".supervisor.json")
        supervisor_path.parent.mkdir(parents=True, exist_ok=True)
        supervisor_path.write_text(json.dumps({
            "pid": child.pid,
            "supervisor_pid": __import__("os").getpid(),
            "started_at": datetime.now(timezone.utc).isoformat(),
            "command": command,
        }, indent=2), encoding="utf8")
        return_code = child.wait()

    results_path = args.output / "results.json"
    if results_path.exists():
        results = json.loads(results_path.read_text(encoding="utf8"))
        if results.get("status") == "running":
            results["status"] = "interrupted"
            results["interruption"] = {
                "reason": "experiment process exited while result state was running",
                "exit_code": return_code,
                "detected_at": datetime.now(timezone.utc).isoformat(),
            }
            results_path.write_text(json.dumps(results, indent=2), encoding="utf8")
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
