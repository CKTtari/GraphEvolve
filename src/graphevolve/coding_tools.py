"""A small DSH-style coding loop over an isolated, in-memory edit workspace."""
from __future__ import annotations

import ast
import fnmatch
import itertools
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .clock import active_monotonic
from .schemas import ChangeRequestArtifact, CodePlanArtifact, FileEdit, TaskContract
from .workspace import WorkspaceManager


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required}}}


_PATH = {"type": "string", "description": "Path relative to the candidate workspace"}
CODING_TOOLS = [
    _tool("list_files", "List task source files and declared data paths.", {}, []),
    _tool("read_file", "Read a file or a line range before editing.", {
        "path": _PATH, "offset": {"type": "integer", "minimum": 1},
        "limit": {"type": "integer", "minimum": 1}}, ["path"]),
    _tool("search_file", "Find literal text in a workspace file; returns matching lines.", {
        "path": _PATH, "query": {"type": "string"}}, ["path", "query"]),
    _tool("search_files", "Find literal text across workspace source files.", {
        "query": {"type": "string"}, "pattern": {"type": "string", "description": "Filename glob, default *.py"}}, ["query"]),
    _tool("create_file", "Create a new editable file.", {
        "path": _PATH, "content": {"type": "string"}, "purpose": {"type": "string"}},
        ["path", "content", "purpose"]),
    _tool("edit_file", "Replace exactly one occurrence in the version you have read.", {
        "path": _PATH, "old_string": {"type": "string"},
        "new_string": {"type": "string"}, "purpose": {"type": "string"}},
        ["path", "old_string", "new_string", "purpose"]),
    _tool("check", "Check Python syntax in edited files; the controller runs the experiment and evaluator.", {}, []),
    _tool("run_checks", "Run only the task's declared smoke and test commands against staged edits.", {}, []),
    _tool("run_command", "Run an argv command in the temporary coding workspace for diagnosis. "
          "Outputs remain available during this coding session; use edit_file for source changes.", {
              "command": {"type": "array", "items": {"type": "string"}, "minItems": 1}}, ["command"]),
    _tool("finish", "Finish after editing and checking the selected experiment.", {
        "summary": {"type": "string"}, "expected_test": {"type": "string"}},
        ["summary", "expected_test"]),
    _tool("request_replan", "Ask the research decision maker to resolve an ambiguity or incompatible experiment declaration.", {
        "issue": {"type": "string"}, "evidence": {"type": "string"},
        "suggested_resolution": {"type": "string"}}, ["issue", "evidence", "suggested_resolution"]),
]


class CodingNeedsReplan(Exception):
    """The selected research declaration needs a decision before implementation."""

    def __init__(self, issue: str, evidence: str, suggested_resolution: str):
        self.issue = issue
        self.evidence = evidence
        self.suggested_resolution = suggested_resolution
        super().__init__(f"{issue}\nEvidence: {evidence}\nSuggested resolution: {suggested_resolution}")


class CodingWorkspace:
    """Stage edits without touching the candidate until the controller applies the plan."""

    def __init__(self, workspace: Path, contract: TaskContract, change: ChangeRequestArtifact,
                 secret_env_names: set[str] | None = None):
        self.workspace = workspace.resolve()
        self.contract = contract
        self.change = change
        self.contents: dict[str, str] = {}
        self.observed: set[str] = set()
        self.edits: list[FileEdit] = []
        self.secret_env_names = {"LLM_API_KEY"} | (secret_env_names or set())
        self._command_temp: tempfile.TemporaryDirectory | None = None
        self._command_root: Path | None = None
        self._diagnostic_seconds = 0.0
        self._diagnostic_commands = 0

    def close(self) -> None:
        if self._command_temp is not None:
            self._command_temp.cleanup()
            self._command_temp = None
            self._command_root = None

    def _path(self, relative: str) -> Path:
        path = (self.workspace / relative).resolve()
        if path == self.workspace or self.workspace not in path.parents or ".git" in Path(relative).parts:
            raise PermissionError("path must be inside the candidate workspace")
        return path

    def _editable(self, relative: str) -> Path:
        path = WorkspaceManager._safe_target(self.workspace, relative, self.contract)
        if self.change.allowed_files and relative not in self.change.allowed_files:
            raise PermissionError("path is not allowed by the selected candidate")
        patterns = self.contract.editable_paths or [self.contract.solution_entrypoint]
        if not any(fnmatch.fnmatch(relative, pattern) for pattern in patterns):
            raise PermissionError("path is not editable under the task contract")
        return path

    def read(self, path: str, offset: int = 1, limit: int = 200) -> str:
        target = self._path(path)
        if path in self.contract.protected_paths and path not in self.contract.allowed_data_paths:
            raise PermissionError("protected task file is not readable")
        patterns = self.contract.editable_paths or [self.contract.solution_entrypoint]
        editable = any(fnmatch.fnmatch(path, pattern) for pattern in patterns)
        if not editable and self._command_root is not None and (self._command_root / path).exists():
            target = self._command_root / path
        if not editable and path not in self.contents:
            start = max(0, offset - 1)
            count = max(1, min(limit, 500))
            lines = []
            size = 0
            with target.open(encoding="utf-8") as handle:
                for i, line in enumerate(itertools.islice(handle, start, start + count)):
                    item = f"{start + i + 1}: {line.rstrip()}"
                    lines.append(item[:max(0, 30000 - size)])
                    size += len(item) + 1
                    if size >= 30000:
                        break
            text = "\n".join(lines)
            self.observed.add(path)
            return f"{path}: lines {start + 1}-{start + len(lines)}\n{text}"
        if path not in self.contents:
            self.contents[path] = target.read_text(encoding="utf-8")
        self.observed.add(path)
        lines = self.contents[path].splitlines()
        start = max(0, offset - 1)
        end = min(len(lines), start + max(1, min(limit, 500)))
        text = "\n".join(f"{i + 1}: {lines[i]}" for i in range(start, end))
        if len(text) > 30000:
            text = text[:30000] + "\n[output truncated; request a smaller line range]"
        return f"{path}: lines {start + 1}-{end} of {len(lines)}\n{text}"

    def search(self, path: str, query: str) -> str:
        target = self._path(path)
        patterns = self.contract.editable_paths or [self.contract.solution_entrypoint]
        editable = any(fnmatch.fnmatch(path, pattern) for pattern in patterns)
        if not editable and self._command_root is not None and (self._command_root / path).exists():
            target = self._command_root / path
        if path in self.contract.protected_paths and path not in self.contract.allowed_data_paths:
            raise PermissionError("protected task file is not readable")
        if not query:
            raise ValueError("query must not be empty")
        if path in self.contents:
            lines = enumerate(self.contents[path].splitlines(), 1)
            matches = list(itertools.islice((f"{i}: {line[:1000]}" for i, line in lines if query in line), 40))
        else:
            matches = []
            with target.open(encoding="utf-8") as handle:
                for i, line in enumerate(handle, 1):
                    if query in line:
                        matches.append(f"{i}: {line.rstrip()[:1000]}")
                        if len(matches) >= 40:
                            break
        return "\n".join(matches) if matches else "No matches."

    def search_files(self, query: str, pattern: str = "*.py",
                     check_budget: Callable[[], None] | None = None) -> str:
        if not query:
            raise ValueError("query must not be empty")
        if "/" in pattern or "\\" in pattern or ".." in pattern:
            raise ValueError("pattern must be a filename glob")
        matches = []
        paths = {p.relative_to(self.workspace).as_posix() for p in self.workspace.rglob(pattern)
                 if p.is_file() and not any(part in {".git", "__pycache__", ".pytest_cache"} for part in p.parts)}
        if self._command_root is not None:
            paths.update(p.relative_to(self._command_root).as_posix()
                         for p in self._command_root.rglob(pattern)
                         if p.is_file() and not any(part in {".git", "__pycache__", ".pytest_cache"} for part in p.parts))
        paths.update(path for path in self.contents if fnmatch.fnmatch(Path(path).name, pattern))
        for path in sorted(paths):
            if check_budget:
                check_budget()
            if path in self.contract.protected_paths or path in self.contract.allowed_data_paths:
                continue
            try:
                found = self.search(path, query)
            except (OSError, ValueError):
                continue
            if found != "No matches.":
                matches.extend(f"{path}:{line}" for line in found.splitlines())
                if len(matches) >= 40:
                    break
        return "\n".join(matches[:40])[:16000] if matches else "No matches."

    def create(self, path: str, content: str, purpose: str) -> str:
        target = self._editable(path)
        if target.exists() or path in self.contents:
            raise ValueError("file already exists; read it and use edit_file")
        self.contents[path] = content
        self.observed.add(path)
        self.edits.append(FileEdit(operation="create", path=path, new_text=content, purpose=purpose))
        return f"Created staged {path}."

    def edit(self, path: str, old_string: str, new_string: str, purpose: str) -> str:
        self._editable(path)
        if path not in self.observed:
            raise ValueError("read the file before editing")
        if path not in self.contents:
            self.contents[path] = self._path(path).read_text(encoding="utf-8")
        if not old_string:
            raise ValueError("old_string must not be empty")
        old = self.contents[path]
        matches = old.count(old_string)
        if matches != 1:
            raise ValueError(f"old_string must match once in the latest staged file; found {matches}")
        if len(old) > 400 and old_string == old:
            raise ValueError("replace only the necessary code, not the whole file")
        self.contents[path] = old.replace(old_string, new_string, 1)
        self.edits.append(FileEdit(operation="replace", path=path, old_text=old_string,
                                   new_text=new_string, purpose=purpose))
        return f"Updated staged {path}; later reads and edits see this version."

    def check(self) -> str:
        errors = []
        for path in sorted({edit.path for edit in self.edits}):
            if path.endswith(".py"):
                try:
                    ast.parse(self.contents[path], filename=path)
                except SyntaxError as exc:
                    errors.append(f"{path}:{exc.lineno}: {exc.msg}")
        return "\n".join(errors) if errors else "Syntax check passed for edited Python files."

    def run_checks(self, check_budget: Callable[[], None]) -> str:
        commands = [command for command in (self.contract.smoke_command, self.contract.test_command) if command]
        if not commands:
            return "No smoke or test commands are declared; the controller will run the experiment."
        return self.run_commands(commands, check_budget)

    def run_commands(self, commands: list[list[str]], check_budget: Callable[[], None]) -> str:
        started = active_monotonic()
        executed = 0

        def report(result: str) -> str:
            self._diagnostic_seconds += active_monotonic() - started
            self._diagnostic_commands += executed
            return (result + f"\nDiagnostic session: {self._diagnostic_commands} commands, "
                    f"{self._diagnostic_seconds:.1f} seconds of local work.")

        if not commands or any(not isinstance(command, list) or not command
                               or any(not isinstance(part, str) for part in command)
                               for command in commands):
            raise ValueError("each command must be a nonempty array of argument strings")
        if self._command_root is None:
            temp = tempfile.TemporaryDirectory(prefix="graphevolve-coding-check-", dir=self.workspace.parent)
            root = Path(temp.name) / "workspace"
            try:
                check_budget()
                shutil.copytree(self.workspace, root, ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache"))
                check_budget()
            except BaseException:
                temp.cleanup()
                raise
            self._command_temp, self._command_root = temp, root
        root = self._command_root
        if root is not None:
            for path in {edit.path for edit in self.edits}:
                target = root / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(self.contents[path], encoding="utf-8")
            results = []
            for command in commands:
                check_budget()
                executed += 1
                with tempfile.TemporaryFile(mode="w+b", dir=root.parent) as output:
                    process = subprocess.Popen(command, cwd=root, stdout=output, stderr=subprocess.STDOUT,
                                               stdin=subprocess.DEVNULL,
                                               env={key: value for key, value in os.environ.items()
                                                    if key not in self.secret_env_names},
                                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    try:
                        while process.poll() is None:
                            check_budget()
                            time.sleep(0.1)
                    except BaseException:
                        process.kill()
                        process.wait()
                        raise
                    output.seek(0, 2)
                    output_size = output.tell()
                    notice = ""
                    if output_size > 8000:
                        log_dir = root / ".graphevolve-command-outputs"
                        log_dir.mkdir(exist_ok=True)
                        log_path = log_dir / f"command-{self._diagnostic_commands + executed}.log"
                        retained = min(output_size, 20_000_000)
                        output.seek(output_size - retained)
                        with log_path.open("wb") as log:
                            shutil.copyfileobj(output, log)
                        scope = "full output" if retained == output_size else "last 20 MB"
                        notice = (f"\n[output truncated; {scope} available via read_file: "
                                  f".graphevolve-command-outputs/{log_path.name}]")
                    output.seek(max(0, output_size - 8000))
                    text = output.read().decode("utf-8", errors="replace")
                    results.append(f"{command}: exit {process.returncode}\n{text}{notice}")
                    if process.returncode != 0:
                        return report("Error: command failed\n" + "\n".join(results))
            return report("\n".join(results))
        raise RuntimeError("unable to initialize the coding workspace")


def build_plan_with_tools(llm: Any, workspace: Path, contract: TaskContract,
                          change: ChangeRequestArtifact, check_budget: Callable[[], None],
                          known_failures: list[dict] | None = None,
                          repair_feedback: dict | None = None) -> CodePlanArtifact:
    secret_name = getattr(llm, "api_key_env", None)
    staged = CodingWorkspace(workspace, contract, change,
                             secret_env_names={secret_name} if secret_name else None)
    try:
        return _drive_coding_tools(llm, staged, contract, change, check_budget, known_failures, repair_feedback)
    finally:
        staged.close()


def _drive_coding_tools(llm: Any, staged: CodingWorkspace, contract: TaskContract,
                        change: ChangeRequestArtifact, check_budget: Callable[[], None],
                        known_failures: list[dict] | None, repair_feedback: dict | None) -> CodePlanArtifact:
    prompt = (
        "Implement one selected experiment. Use read_file before editing existing files; "
        "make focused edits, inspect tool errors and correct them. Use check, and run_checks when "
        "declared tests are useful. Use run_command for targeted diagnostics when needed; its working files "
        "persist only within this coding session, so use create_file and edit_file for implementation. "
        "Prefer small checks that answer a specific question. Once implementation and checks succeed, finish; "
        "avoid repeating expensive full runs without a change or a specific new diagnostic purpose. "
        "If an experiment declaration is ambiguous or impossible, request_replan with concrete evidence "
        "and a suggested resolution; keep the research question intact. Resolve ordinary technical errors yourself. "
        "Do not change unrelated behavior or invent an evaluator result. The controller "
        "runs the declared experiment and independent evaluator after this coding step.\n"
        + json.dumps({"task": contract.llm_context(), "selected_experiment": change.model_dump(mode="json"),
                      "known_failures": known_failures or [], "repair_feedback": repair_feedback},
                     ensure_ascii=False)
    )
    messages = [{"role": "system", "content": "You are a coding agent. Read, edit, and check the candidate."},
                {"role": "user", "content": prompt}]

    def record(name: str, args: dict, result: str, started: float) -> None:
        path = getattr(llm, "log_path", None)
        if path is None:
            return
        def redact(value: str) -> str:
            for key, secret in os.environ.items():
                if secret and len(secret) >= 8 and any(word in key.upper() for word in ("KEY", "TOKEN", "SECRET", "PASSWORD")):
                    value = value.replace(secret, "[REDACTED]")
            return re.sub(r"\bsk-[A-Za-z0-9_-]{12,}", "[REDACTED]", value)

        path = Path(path).with_name("coding_tools.jsonl")
        tool_path = args.get("path")
        event = {"at": datetime.now(UTC).isoformat(), "tool": name,
                 "path": redact(tool_path) if isinstance(tool_path, str) else None,
                 "elapsed_seconds": round(active_monotonic() - started, 3),
                 "error": redact(result[:2000]) if result.startswith("Error:") else None}
        if name == "run_command" and isinstance(args.get("command"), list):
            event["command"] = [redact(str(part)) for part in args["command"]]
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")

    turns = 0
    while True:
        check_budget()
        turns += 1
        if turns > 1 and turns % 50 == 0:
            messages.append({"role": "user", "content":
                             f"You have used {turns - 1} coding turns. Continue if useful; "
                             "if the selected experiment cannot be implemented, use request_replan with evidence."})
        message = llm.coding_tool_turn(messages, CODING_TOOLS)
        message.setdefault("role", "assistant")
        messages.append(message)
        calls = message.get("tool_calls") or []
        if not calls:
            messages.append({"role": "user", "content": "Use the supplied tools to edit and finish."})
            continue
        for call in calls:
            tool_started = active_monotonic()
            fn = call.get("function") or {}
            name = fn.get("name", "")
            args: dict = {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
                if not isinstance(args, dict):
                    args = {}
                    raise TypeError("tool arguments must be a JSON object")
                if name == "list_files":
                    paths = {p.relative_to(staged.workspace).as_posix()
                             for p in staged.workspace.rglob("*.py")
                             if ".git" not in p.parts and "__pycache__" not in p.parts}
                    if staged._command_root is not None:
                        paths.update(p.relative_to(staged._command_root).as_posix()
                                     for p in staged._command_root.rglob("*.py")
                                     if ".git" not in p.parts and "__pycache__" not in p.parts)
                    paths.update(path for path in staged.contents if path.endswith(".py"))
                    result = json.dumps({"source_files": sorted(paths)[:100],
                                         "data_paths": contract.allowed_data_paths})
                elif name == "read_file":
                    result = staged.read(**args)
                elif name == "search_file":
                    result = staged.search(**args)
                elif name == "search_files":
                    result = staged.search_files(**args, check_budget=check_budget)
                elif name == "create_file":
                    result = staged.create(**args)
                elif name == "edit_file":
                    result = staged.edit(**args)
                elif name == "check":
                    result = staged.check()
                elif name == "run_checks":
                    result = staged.run_checks(check_budget)
                elif name == "run_command":
                    result = staged.run_commands([args["command"]], check_budget)
                elif name == "finish":
                    if not staged.edits:
                        raise ValueError("no edit has been made")
                    check = staged.check()
                    if not check.startswith("Syntax check passed"):
                        raise ValueError(check)
                    record(name, args, "finished", tool_started)
                    return CodePlanArtifact(summary=args["summary"], expected_test=args["expected_test"],
                                            edits=staged.edits)
                elif name == "request_replan":
                    if not all(isinstance(args.get(key), str) for key in
                               ("issue", "evidence", "suggested_resolution")):
                        raise TypeError("issue, evidence and suggested_resolution must be text")
                    issue, evidence, resolution = (args[key].strip() for key in
                                                   ("issue", "evidence", "suggested_resolution"))
                    if not all((issue, evidence, resolution)):
                        raise ValueError("issue, evidence and suggested_resolution are required")
                    record(name, args, "Error: " + issue, tool_started)
                    raise CodingNeedsReplan(issue, evidence, resolution)
                else:
                    raise ValueError(f"unknown tool: {name}")
            except (OSError, ValueError, TypeError, KeyError, PermissionError) as exc:
                result = f"Error: {type(exc).__name__}: {exc}"
            record(name, args, result, tool_started)
            messages.append({"role": "tool", "tool_call_id": call.get("id"), "content": result})
