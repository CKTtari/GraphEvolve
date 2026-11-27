"""A small DSH-style coding loop over an isolated, in-memory edit workspace."""
from __future__ import annotations

import ast
import difflib
import fnmatch
import hashlib
import itertools
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .clock import active_monotonic
from .llm import LLMTransientError
from .schemas import ChangeRequestArtifact, CodePlanArtifact, FileEdit, TaskContract
from .workspace import WorkspaceManager


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required}}}


def _source_window(path: str, lines: list[str], offset: int, limit: int,
                   read_tool: str = "read_file") -> str:
    """Bound a new read result without rewriting the conversation prefix."""
    start = max(0, offset - 1)
    end = min(len(lines), start + max(1, min(limit, 500)))
    rendered: list[str] = []
    size = 0
    for index in range(start, end):
        line = lines[index]
        item = f"{index + 1}: {line[:2000]}" + (" [line clipped]" if len(line) > 2000 else "")
        if size + len(item) > 30000:
            break
        rendered.append(item)
        size += len(item) + 1
    through = start + len(rendered)
    footer = (f"\n[More lines: {read_tool} offset={through + 1}, limit={max(1, min(limit, 500))}.]"
              if through < len(lines) else "\n[End of file.]")
    return f"{path}: lines {start + 1}-{through} of {len(lines)}\n" + "\n".join(rendered) + footer


_PATH = {"type": "string", "description": "Path relative to the candidate workspace"}
CODING_TOOLS = [
    _tool("list_files", "List task source files and declared data paths.", {}, []),
    _tool("read_file", "Read a file or a line range before editing. Use search_file to locate optional APIs. "
          "The default window for supporting files is 80 lines.", {
        "path": _PATH, "offset": {"type": "integer", "minimum": 1},
        "limit": {"type": "integer", "minimum": 1},
        "refresh": {"type": "boolean", "description": "Return unchanged content again instead of a reference"}}, ["path"]),
    _tool("read_parent_file", "Read the unchanged parent version of an editable source file.", {
        "path": _PATH, "offset": {"type": "integer", "minimum": 1},
        "limit": {"type": "integer", "minimum": 1},
        "refresh": {"type": "boolean", "description": "Return unchanged content again instead of a reference"}}, ["path"]),
    _tool("search_file", "Find literal text with nearby source lines; use read_file for a larger range.", {
        "path": _PATH, "query": {"type": "string"},
        "context": {"type": "integer", "minimum": 0, "maximum": 8}}, ["path", "query"]),
    _tool("search_files", "Find literal text across workspace source files.", {
        "query": {"type": "string"}, "pattern": {"type": "string", "description": "Filename glob, default *.py"}}, ["query"]),
    _tool("create_file", "Create an implementation file permitted by both the task and selected candidate. "
          "Use run_command with Python -c for temporary diagnostic scripts.", {
        "path": _PATH, "content": {"type": "string"}, "purpose": {"type": "string"}},
        ["path", "content", "purpose"]),
    _tool("edit_file", "Replace exactly one occurrence in the version you have read.", {
        "path": _PATH, "old_string": {"type": "string"},
        "new_string": {"type": "string"},
        "purpose": {"type": "string", "description": "Optional edit rationale; defaults to the experiment title"}},
        ["path", "old_string", "new_string"]),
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
                 secret_env_names: set[str] | None = None, parent_sources: dict[str, str] | None = None):
        self.workspace = workspace.resolve()
        self.contract = contract
        self.change = change
        self.contents: dict[str, str] = {}
        self.observed: set[str] = set()
        self.edits: list[FileEdit] = []
        self.parent_sources = dict(parent_sources or {})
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
            raise PermissionError(
                f"implementation path must be in selected allowed_files={self.change.allowed_files}. "
                "For temporary diagnostics use run_command with the declared Python executable and -c; "
                "its files persist within this coding session without becoming implementation edits.")
        patterns = self.contract.editable_paths or [self.contract.solution_entrypoint]
        if not any(fnmatch.fnmatch(relative, pattern) for pattern in patterns):
            raise PermissionError(
                f"implementation path must match task editable_paths={patterns}. "
                "Use run_command with Python -c for temporary diagnostics.")
        return path

    def read_parent(self, path: str, offset: int = 1, limit: int = 200) -> str:
        if path not in self.parent_sources:
            raise FileNotFoundError("no parent snapshot for this editable path")
        lines = self.parent_sources[path].splitlines()
        return _source_window(f"Parent {path}", lines, offset, limit, "read_parent_file")

    def read(self, path: str, offset: int = 1, limit: int | None = None) -> str:
        target = self._path(path)
        if path in self.contract.protected_paths and path not in self.contract.allowed_data_paths:
            raise PermissionError("protected task file is not readable")
        patterns = self.contract.editable_paths or [self.contract.solution_entrypoint]
        editable = any(fnmatch.fnmatch(path, pattern) for pattern in patterns)
        if limit is None:
            limit = 200 if editable else 80
        if not editable and self._command_root is not None and (self._command_root / path).exists():
            target = self._command_root / path
        if not editable and path not in self.contents:
            start = max(0, offset - 1)
            count = max(1, min(limit, 500))
            lines = []
            size = 0
            has_more = False
            with target.open(encoding="utf-8") as handle:
                for i, line in enumerate(itertools.islice(handle, start, start + count + 1)):
                    if i == count or size >= 30000:
                        has_more = True
                        break
                    item = f"{start + i + 1}: {line.rstrip()}"
                    lines.append(item[:max(0, 30000 - size)])
                    size += len(item) + 1
            text = "\n".join(lines)
            if has_more:
                text += f"\n[More lines: read_file offset={start + len(lines) + 1}, limit={count}.]"
            self.observed.add(path)
            return f"{path}: lines {start + 1}-{start + len(lines)}\n{text}"
        if path not in self.contents:
            self.contents[path] = target.read_text(encoding="utf-8")
        self.observed.add(path)
        lines = self.contents[path].splitlines()
        return _source_window(path, lines, offset, limit)

    def search(self, path: str, query: str, context: int = 2) -> str:
        target = self._path(path)
        patterns = self.contract.editable_paths or [self.contract.solution_entrypoint]
        editable = any(fnmatch.fnmatch(path, pattern) for pattern in patterns)
        if not editable and self._command_root is not None and (self._command_root / path).exists():
            target = self._command_root / path
        if path in self.contract.protected_paths and path not in self.contract.allowed_data_paths:
            raise PermissionError("protected task file is not readable")
        if not query:
            raise ValueError("query must not be empty")
        context = max(0, min(context, 8))

        def windows(lines) -> str:
            previous: deque = deque(maxlen=context)
            selected: dict[int, str] = {}
            hits, through, size = 0, 0, 0
            capped = False
            for number, raw in enumerate(lines, 1):
                line = raw.rstrip("\r\n")[:2000]
                if query in raw and hits < 40:
                    hits += 1
                    through = number + context
                    for prior_number, prior_line in previous:
                        if prior_number not in selected:
                            selected[prior_number] = prior_line
                            size += len(prior_line) + 16
                if number <= through:
                    selected[number] = line
                    size += len(line) + 16
                previous.append((number, line))
                if size >= 16000 or (hits >= 40 and number >= through):
                    capped = True
                    break
            if not hits:
                return "No matches."
            result = "\n".join(f"{number}: {line}" for number, line in selected.items())
            if capped:
                result += "\n[Search capped; narrow the query or use read_file with offset/limit.]"
            return result

        if path in self.contents:
            return windows(self.contents[path].splitlines())
        with target.open(encoding="utf-8") as handle:
            return windows(handle)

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

    def edit(self, path: str, old_string: str, new_string: str, purpose: str | None = None) -> str:
        self._editable(path)
        if path not in self.observed:
            raise ValueError("read the file before editing")
        if path not in self.contents:
            self.contents[path] = self._path(path).read_text(encoding="utf-8")
        if not old_string:
            raise ValueError("old_string must not be empty")
        old = self.contents[path]
        if old_string == new_string:
            raise ValueError("old_string and new_string must differ")
        matches = old.count(old_string)
        if matches != 1:
            lines = old.splitlines()
            anchor = next((line.strip() for line in old_string.splitlines() if line.strip()), "")
            similar = difflib.get_close_matches(anchor, [line.strip() for line in lines], n=1, cutoff=0.6)
            hint = " Use search_file to locate the current code."
            if similar:
                index = next(i for i, line in enumerate(lines) if line.strip() == similar[0])
                excerpt = "\n".join(f"{i + 1}: {lines[i][:500]}"
                                    for i in range(max(0, index - 2), min(len(lines), index + 3)))
                hint = f" Nearby current code (approximate location; verify the exact text):\n{excerpt}"
            raise ValueError(f"old_string must match once in the latest staged file; found {matches}." + hint)
        if len(old) > 400 and old_string == old:
            raise ValueError("replace only the necessary code, not the whole file")
        self.contents[path] = old.replace(old_string, new_string, 1)
        self.edits.append(FileEdit(operation="replace", path=path, old_text=old_string,
                                   new_text=new_string, purpose=purpose or self.change.title))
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
                    if output_size > 8000:
                        output.seek(0)
                        head = output.read(4000).decode("utf-8", errors="replace")
                        output.seek(output_size - 4000)
                        tail = output.read().decode("utf-8", errors="replace")
                        text = f"{head}\n[... {output_size - 8000} bytes omitted ...]\n{tail}"
                    else:
                        output.seek(0)
                        text = output.read().decode("utf-8", errors="replace")
                    # The assistant's tool call and audit already contain argv.
                    # Echoing long inline programs here doubles their context cost.
                    results.append(f"Command {self._diagnostic_commands + executed}: "
                                   f"exit {process.returncode}\n{text or '(no output)'}{notice}")
                    if process.returncode != 0:
                        return report("Error: command failed\n" + "\n".join(results))
            return report("\n".join(results))
        raise RuntimeError("unable to initialize the coding workspace")


def build_plan_with_tools(llm: Any, workspace: Path, contract: TaskContract,
                          change: ChangeRequestArtifact, check_budget: Callable[[], None],
                          known_failures: list[dict] | None = None,
                          repair_feedback: dict | None = None,
                          parent_sources: dict[str, str] | None = None) -> CodePlanArtifact:
    secret_name = getattr(llm, "api_key_env", None)
    if parent_sources is None:
        parent_sources = {}
        for pattern in contract.editable_paths or [contract.solution_entrypoint]:
            for path in workspace.glob(pattern):
                if path.is_file():
                    relative = path.relative_to(workspace).as_posix()
                    target = WorkspaceManager._safe_target(workspace, relative, contract)
                    parent_sources[relative] = target.read_text(encoding="utf-8")
    staged = CodingWorkspace(workspace, contract, change,
                             secret_env_names={secret_name} if secret_name else None,
                             parent_sources=parent_sources)
    try:
        return _drive_coding_tools(llm, staged, contract, change, check_budget, known_failures, repair_feedback)
    finally:
        staged.close()


def _project_coding_context(messages: list[dict], character_limit: int | None = None) -> list[dict]:
    """Keep an append-only prefix unless an explicit context limit is reached."""
    turns = [i for i, message in enumerate(messages) if message.get("role") == "assistant"]
    if (character_limit is None or len(turns) <= 4 or
            sum(len(json.dumps(m, ensure_ascii=False)) for m in messages) < character_limit):
        return messages
    first, cutoff = turns[0], turns[-4]
    old = messages[first:cutoff]
    results = {m.get("tool_call_id"): str(m.get("content") or "")
               for m in old if m.get("role") == "tool"}
    actions: list[str] = []
    errors: list[str] = []
    for message in old:
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            fn = call.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
                if not isinstance(args, dict):
                    args = {}
            except (TypeError, ValueError):
                args = {}
            target = args.get("path", args.get("command", ""))
            target = json.dumps(target, ensure_ascii=False)[:200] if target else ""
            result = results.get(call.get("id"), "")
            line = f"{fn.get('name', 'tool')} {target}: "
            if result.startswith("Error:"):
                line += result[:700]
                errors.append(line)
            elif fn.get("name") == "run_command":
                line += result[-500:]
            else:
                line += "completed" if result else "no recorded result"
            actions.append(line)
    summary = ("Earlier coding actions are summarized below; edits are already in the current staged "
               "workspace. Read current files or rerun a targeted diagnostic when exact content is needed. "
               "The task and selected experiment above remain in force.\nRecent older actions:\n" +
               "\n".join(actions[-20:]) + "\nEarlier errors (may have been repaired):\n" +
               "\n".join(errors[-5:]))
    return messages[:first] + [{"role": "user", "content": summary}] + messages[cutoff:]


def _drive_coding_tools(llm: Any, staged: CodingWorkspace, contract: TaskContract,
                        change: ChangeRequestArtifact, check_budget: Callable[[], None],
                        known_failures: list[dict] | None, repair_feedback: dict | None) -> CodePlanArtifact:
    prompt = (
        "Implement one selected experiment. Use read_file before editing existing files; "
        "make focused edits, inspect tool errors and correct them. Use read_parent_file when exact "
        "comparison with the original parent is needed. Locate code with search_files/search_file, "
        "then read only the relevant range; tool output names continuation ranges when needed. "
        "Use check, and run_checks when "
        "declared tests are useful. Use run_command for targeted diagnostics when needed; its working files "
        "persist only within this coding session, so use create_file and edit_file for implementation. "
        "create_file is restricted to declared implementation paths. For auxiliary diagnostic scripts use "
        "run_command with the declared Python executable and -c, optionally writing a session-only file there. "
        "Prefer small checks that answer a specific question. Once implementation and checks succeed, finish; "
        "avoid repeating expensive full runs without a change or a specific new diagnostic purpose. "
        "Diagnostics establish technical correctness and the selected experimental contrast, not a better score. "
        "Report a valid negative result and finish rather than changing features or searching configurations "
        "outside the selected declaration. Only perform tuning explicitly included in that declaration; "
        "leave follow-up research choices to the research decision maker so they are recorded in the graphs. "
        "If an experiment declaration is ambiguous or impossible, request_replan with concrete evidence "
        "and a suggested resolution; keep the research question intact. Resolve ordinary technical errors yourself. "
        "The task contract takes precedence over candidate declarations and repair feedback. If a requested "
        "repair would violate the task, request_replan citing both clauses instead of applying it. "
        "Do not change unrelated behavior or invent an evaluator result. "
        "For a child version, retain parent outputs/components unless the selected experiment explicitly authorizes "
        "their replacement or removal. A method map listing only additions is not permission to discard the parent. "
        "If retaining versus replacing changes the intended comparison and is genuinely ambiguous, use request_replan. "
        "The controller runs the declared experiment and independent evaluator after this coding step.\n"
        + f"Execution environment: os.name={os.name}; Python={contract.run_command[0] if contract.run_command else 'not declared'}. "
        "Commands are argument arrays executed directly, without shell aliases or shell builtins. "
        "Use list_files for discovery and the declared Python executable for Python diagnostics.\n"
        + json.dumps({"selected_experiment": change.model_dump(mode="json"),
                      "known_failures": known_failures or [], "repair_feedback": repair_feedback},
                     ensure_ascii=False)
    )
    system = (
        "You are a coding agent. Read, edit, and check the candidate. The following task contract is "
        "authoritative. Candidate declarations and repair feedback cannot override it; use request_replan "
        "with the conflicting clauses when they disagree.\nTask contract:\n"
        + json.dumps(contract.llm_context(), ensure_ascii=False, separators=(",", ":"))
    )
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": prompt}]
    session_started = active_monotonic()
    initial_api_wait = getattr(llm, 'api_wait_seconds', 0.0)
    initial_token_seconds = getattr(getattr(llm, 'token_budget', None), 'seconds', 0.0)
    independent_remaining = getattr(llm, 'request_remaining_seconds', None)
    execution_checks: list[dict] = []

    def current_checks() -> list[dict]:
        return [row for row in execution_checks if row['edit_count'] == len(staged.edits)][-3:]

    def record(name: str, args: dict, result: str, started: float) -> None:
        def redact(value: str) -> str:
            for key, secret in os.environ.items():
                if secret and len(secret) >= 8 and any(word in key.upper() for word in ("KEY", "TOKEN", "SECRET", "PASSWORD")):
                    value = value.replace(secret, "[REDACTED]")
            return re.sub(r"\bsk-[A-Za-z0-9_-]{12,}", "[REDACTED]", value)

        if name in {'run_command', 'run_checks', 'check'}:
            execution_checks.append({'tool': name, 'edit_count': len(staged.edits),
                                     'result': redact(result[:1500] + ('\n...\n' + result[-1500:] if len(result) > 1500 else ''))})
            del execution_checks[:-6]
        path = getattr(llm, "log_path", None)
        if path is None:
            return
        path = Path(path).with_name("coding_tools.jsonl")
        tool_path = args.get("path")
        event = {"at": datetime.now(UTC).isoformat(), "tool": name,
                 "path": redact(tool_path) if isinstance(tool_path, str) else None,
                 "elapsed_seconds": round(active_monotonic() - started, 3),
                 "argument_chars": len(json.dumps(args, ensure_ascii=False)),
                 "result_chars": len(result),
                 "error": redact(result[:2000]) if result.startswith("Error:") else None}
        if name == "run_command" and isinstance(args.get("command"), list):
            event["command"] = [redact(str(part)) for part in args["command"]]
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")

    turns = 0
    validated_edit_count: int | None = None
    read_results: dict[str, str] = {}
    while True:
        check_budget()
        token_budget = getattr(llm, 'token_budget', None)
        limit = getattr(llm, 'resource_limit_seconds', None)
        if token_budget is not None and limit is not None:
            remaining = (independent_remaining() if callable(independent_remaining)
                         else limit - (active_monotonic() - llm.resource_started
                                       - llm.api_wait_seconds + token_budget.seconds))
            reserve = max(contract.finalization_reserve_seconds,
                          getattr(llm, 'coding_delivery_reserve_seconds', 300.0))
            if (remaining <= reserve and staged.edits and validated_edit_count == len(staged.edits)
                    and staged.check().startswith('Syntax check passed')):
                summary = ('Submit the unchanged output-producing implementation to independent review '
                           'at the delivery reserve boundary: ' + change.title)
                record('finish_for_budget', {}, summary, active_monotonic())
                return CodePlanArtifact(summary=summary, expected_test='Independent execution and evaluation',
                                        edits=staged.edits, execution_checks=current_checks())
        turns += 1
        if turns > 1 and turns % 50 == 0:
            messages.append({"role": "user", "content":
                             f"You have used {turns - 1} coding turns. Identify any remaining implementation "
                             "or declared validation issue; finish when these are resolved, even if the result is poor. "
                             "If the selected experiment cannot be implemented, use request_replan with evidence."})
        projected = _project_coding_context(messages, getattr(llm, "coding_context_char_limit", None))
        if projected is not messages:
            messages[:] = projected
        try:
            message = llm.coding_tool_turn(messages, CODING_TOOLS)
        except LLMTransientError:
            # Keep all staged edits and tool results; the next loop checks the
            # local research budget before retrying the same request.
            continue
        message.setdefault("role", "assistant")
        messages.append(message)
        calls = message.get("tool_calls") or []
        if not calls:
            # A prose-only/empty response cannot advance executable work. Request
            # an explicit tool action while retaining the provider's reasoning chain.
            llm.coding_tool_choice = 'required'
            reminder = {"role": "user", "content":
                        "Your previous response made no tool call. Call a supplied tool to perform "
                        "the next concrete step, finish completed work, or request_replan with evidence."}
            messages.append(reminder)
            record('missing_tool_call', {}, 'Requesting an explicit tool action.', active_monotonic())
            continue
        llm.coding_tool_choice = 'auto'
        for index, call in enumerate(calls):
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
                    result = staged.read(**{k: v for k, v in args.items() if k != 'refresh'})
                elif name == "read_parent_file":
                    result = staged.read_parent(**{k: v for k, v in args.items() if k != 'refresh'})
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
                    previous_outputs = {
                        path: (staged._command_root / path).stat().st_mtime_ns
                        for path in contract.required_outputs
                        if staged._command_root is not None and (staged._command_root / path).is_file()}
                    result = staged.run_commands([args["command"]], check_budget)
                    if (not result.startswith("Error:") and contract.required_outputs
                            and staged._command_root is not None
                            and all((staged._command_root / path).is_file()
                                    and (staged._command_root / path).stat().st_mtime_ns != previous_outputs.get(path)
                                    for path in contract.required_outputs)):
                        validated_edit_count = len(staged.edits)
                        result += ("\nRequired outputs were produced by this successful command. "
                                   "If the declared checks are satisfied, finish now for independent review and evaluation; "
                                   "a weak validation score is a result to report, not a technical error to repair.")
                elif name == "finish":
                    if not staged.edits:
                        raise ValueError("no edit has been made")
                    check = staged.check()
                    if not check.startswith("Syntax check passed"):
                        raise ValueError(check)
                    record(name, args, "finished", tool_started)
                    return CodePlanArtifact(summary=args["summary"], expected_test=args["expected_test"],
                                            edits=staged.edits, execution_checks=current_checks())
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
            if name in {'run_command', 'check', 'run_checks'} and result.startswith(('Error:', 'Syntax check failed')):
                validated_edit_count = None
            if name in {'read_file', 'read_parent_file'} and not result.startswith('Error:'):
                digest = hashlib.sha256(result.encode('utf8')).hexdigest()
                previous_call = read_results.get(digest)
                # Reference only evidence still present in the actual request.
                # Context compaction, edits or an explicit refresh force a full read.
                if not args.get('refresh') and previous_call and any(
                        m.get('role') == 'tool' and m.get('tool_call_id') == previous_call for m in messages):
                    result = (f"Requested range unchanged from read tool_call_id={previous_call}; "
                              "use that existing numbered source. Set refresh=true to return it again.")
                else:
                    read_results[digest] = call.get('id')
            record(name, args, result, tool_started)
            token_budget = getattr(llm, "token_budget", None)
            if callable(independent_remaining) and index == len(calls) - 1:
                result += f"\nLocal research time remaining: {independent_remaining():.1f} seconds."
                for label, attribute in (('Input', 'request_input_tokens_remaining'),
                                         ('Output', 'request_output_tokens_remaining')):
                    available = getattr(llm, attribute, None)
                    if callable(available):
                        result += f" {label} tokens remaining: {available():,}."
            elif token_budget is not None and not callable(independent_remaining):
                result += f"\nTotal run token-equivalent cost so far: {token_budget.seconds:.1f} seconds."
                session_cost = (active_monotonic() - session_started
                                - (getattr(llm, 'api_wait_seconds', 0.0) - initial_api_wait)
                                + token_budget.seconds - initial_token_seconds)
                result += (f" Current coding session resource cost: {session_cost:.1f} seconds; "
                           f"selected experiment total estimate: {change.estimated_seconds:.1f} seconds. "
                           "If diagnostics exceed the estimate, continue only for a concrete unresolved "
                           "implementation or declared check; submit a valid negative experiment instead of tuning.")
                limit = getattr(llm, "resource_limit_seconds", None)
                if limit is not None:
                    spent = active_monotonic() - llm.resource_started - llm.api_wait_seconds + token_budget.seconds
                    result += (f" Remaining total resource budget: {max(0, limit-spent):.1f} seconds; "
                               f"delivery reserve: {getattr(llm, 'coding_delivery_reserve_seconds', 300.0):.1f} seconds "
                               "for independent review, execution and assessment. Once ready, submit rather than "
                               "using this reserve for optional configuration comparisons.")
            messages.append({"role": "tool", "tool_call_id": call.get("id"), "content": result})
