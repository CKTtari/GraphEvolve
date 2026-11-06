"""Prepare matched-budget trials offline; execution requires an explicit flag."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_profile(profile: dict) -> None:
    for key in ("budget_seconds", "step_safety_cap", "threads"):
        if not isinstance(profile[key], int) or profile[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if profile["api_key_env"] != "LLM_API_KEY":
        raise ValueError("The local MLEvolve backend expects LLM_API_KEY")
    if profile["gpu_enabled"] or profile["external_prior_evidence"]:
        raise ValueError("This profile compares CPU-only, fresh-history trials")
    if not profile["online_memory"]:
        raise ValueError("Both systems must retain their native online memory")
    if not profile["cpu_ids"] or len(set(profile["cpu_ids"])) != len(profile["cpu_ids"]):
        raise ValueError("cpu_ids must contain distinct logical CPU IDs")
    if any(not isinstance(cpu, int) or cpu < 0 for cpu in profile["cpu_ids"]):
        raise ValueError("CPU IDs must be nonnegative integers")


def build_plan(profile: dict, task: str, system: str, output: Path) -> dict:
    validate_profile(profile)
    adapter = ROOT / profile["tasks"][task]
    contract = read_json(adapter / "task_contract.json")
    public_files = contract["allowed_data_paths"]
    for name in public_files:
        if not (adapter / "task" / name).is_file():
            raise FileNotFoundError(f"Prepare the task data first: {adapter / 'task' / name}")
    return {
        "system": system,
        "task": task,
        "settings": profile,
        "adapter": str(adapter),
        "trial_dir": str(output / f"{task}-{system}-seed{profile['seed']}"),
        "project_id": f"{output.name}-{task}-{system}-seed{profile['seed']}",
        "mlevolve_repository": str(ROOT.parent / "cache" / "mlevolve"),
        "public_data_sha256": {
            name: file_hash(adapter / "task" / name) for name in public_files
        },
        "contract_sha256": file_hash(adapter / "task_contract.json"),
        "description_sha256": file_hash(adapter / "mlevolve_description.md"),
        "metric_name": contract["metric_name"],
        "maximize_metric": contract["maximize_metric"],
    }


def prepare(profile_path: Path, output: Path) -> list[Path]:
    profile = read_json(profile_path)
    # Build everything before creating output; never overwrite an existing batch.
    plans = [
        build_plan(profile, task, system, output)
        for task in profile["tasks"]
        for system in ("mlevolve", "graphevolve")
    ]
    output.mkdir(parents=True, exist_ok=False)
    paths = []
    for plan in plans:
        path = output / f"{plan['task']}-{plan['system']}.json"
        path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        paths.append(path)
    return paths


def trial_environment(settings: dict) -> dict[str, str]:
    environment = dict(os.environ)
    environment.update({
        "PYTHONHASHSEED": str(settings["seed"]),
        "EXPERIMENT_SEED": str(settings["seed"]),
        "CUDA_VISIBLE_DEVICES": "",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONUNBUFFERED": "1",
    })
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        environment[name] = str(settings["threads"])
    return environment


def verify_inputs(plan: dict) -> None:
    adapter = Path(plan["adapter"])
    for name, expected in plan["public_data_sha256"].items():
        if file_hash(adapter / "task" / name) != expected:
            raise ValueError(f"Public data changed after preparation: {name}")
    for filename, key in (("task_contract.json", "contract_sha256"),
                          ("mlevolve_description.md", "description_sha256")):
        if file_hash(adapter / filename) != plan[key]:
            raise ValueError(f"Task interface changed after preparation: {filename}")


def stop_process_tree(process: subprocess.Popen) -> None:
    import psutil

    try:
        parent = psutil.Process(process.pid)
        children = parent.children(recursive=True)
    except psutil.NoSuchProcess:
        process.wait()
        return
    for child in children:
        try:
            child.terminate()
        except psutil.NoSuchProcess:
            pass
    process.terminate()
    _, alive = psutil.wait_procs(children, timeout=2)
    for child in alive:
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def execute(plan_path: Path) -> dict:
    plan = read_json(plan_path)
    settings = plan["settings"]
    validate_profile(settings)
    verify_inputs(plan)
    if not os.environ.get(settings["api_key_env"]):
        raise RuntimeError(f"Missing environment variable {settings['api_key_env']}")
    # The directory is a cold-start boundary, not a resume target.
    trial_dir = Path(plan["trial_dir"])
    trial_dir.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    status = "failed"
    with (trial_dir / "console.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "_child", str(plan_path)],
            env=trial_environment(settings), stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            remaining = max(0, settings["budget_seconds"] - (time.monotonic() - started))
            process.wait(timeout=remaining)
            status = "finished" if process.returncode == 0 else "failed"
        except subprocess.TimeoutExpired:
            status = "budget_exhausted"
            stop_process_tree(process)
        except BaseException:
            stop_process_tree(process)
            raise
        finally:
            record = {
                "system": plan["system"], "task": plan["task"],
                "budget_seconds": settings["budget_seconds"],
                "wall_seconds": time.monotonic() - started,
                "status": status, "returncode": process.returncode,
                "plan": str(plan_path),
            }
            (trial_dir / "execution.json").write_text(
                json.dumps(record, indent=2) + "\n", encoding="utf-8"
            )
    return record


def seed_instruction(settings: dict) -> str:
    return (
        f"Experiment seed: {settings['seed']}. Use this seed for data splitting and "
        f"stochastic training. CPU-only execution uses {len(settings['cpu_ids'])} logical CPUs "
        f"and at most {settings['threads']} library threads. No external data or pretrained "
        "predictors are supplied. The shared time budget includes planning, coding and repair."
    )


def run_graph(plan: dict) -> None:
    from graphevolve.llm import OpenAICompatibleLLM
    from graphevolve.orchestrator import GraphEvolve
    from graphevolve.schemas import TaskContract

    settings = plan["settings"]
    adapter = Path(plan["adapter"])
    trial_dir = Path(plan["trial_dir"])
    payload = read_json(adapter / "task_contract.json")
    payload["workspace_template"] = str(adapter / "task")
    payload["private_evaluator_dir"] = str(adapter / "private_evaluator")
    payload["execution_hard_timeout_seconds"] = None
    payload["description"] += "\n" + seed_instruction(settings)
    contract = TaskContract.model_validate(payload)
    llm = OpenAICompatibleLLM(
        settings["model"], settings["api_key_env"], settings["base_url"],
        log_path=trial_dir / "llm_calls.jsonl",
    )
    engine = GraphEvolve(trial_dir, llm, project_id=plan["project_id"])
    engine.run_research(contract, settings["budget_seconds"], settings["step_safety_cap"])


def mlevolve_overrides(plan: dict, native_config: dict) -> dict:
    settings = plan["settings"]
    adapter = Path(plan["adapter"])
    description = (adapter / "mlevolve_description.md").read_text(encoding="utf-8")
    # Preserve the upstream fusion window's fraction of its total budget.
    # Leaving the native six-hour trigger unchanged would disable it in five hours.
    scale = settings["budget_seconds"] / native_config["agent"]["time_limit"]
    search = native_config["agent"]["search"]
    stage = {
        "model": settings["model"], "temp": 0.2,
        "base_url": settings["base_url"], "api_key": "ENV:LLM_API_KEY",
    }
    return {
        "data_dir": str(adapter / "task"), "dataset_dir": str(adapter),
        "desc_file": None, "goal": description + "\n" + seed_instruction(settings),
        "eval": None, "exp_name": plan["project_id"],
        "exp_id": read_json(adapter / "task_contract.json")["task_id"],
        "log_dir": plan["trial_dir"], "workspace_dir": plan["trial_dir"],
        "copy_data": True, "preprocess_data": False, "use_grading_server": False,
        "start_cpu_id": 0, "cpu_number": len(settings["cpu_ids"]),
        "exec": {"timeout": settings["budget_seconds"]},
        "agent": {
            "steps": settings["step_safety_cap"], "time_limit": settings["budget_seconds"],
            "seed": settings["seed"], "code": stage, "feedback": stage,
            "use_global_memory": True, "memory_embedding_device": "cpu",
            "memory_embedding_model_path": settings["mlevolve_embedding_model"],
            "search": {
                "parallel_search_num": 1, "num_gpus": 0,
                "fusion_min_time_hours": search["fusion_min_time_hours"] * scale,
                "fusion_max_time_hours": search["fusion_max_time_hours"] * scale,
            },
        },
        "coldstart": {"use_coldstart": False, "description": ""},
        "init_solution": {"use": False},
    }


def require_fresh_online_memory(memory) -> None:
    if memory is None:
        raise RuntimeError("MLEvolve online memory failed; comparison must not silently disable it")
    if memory.records:
        raise RuntimeError("A fresh comparison must not load historical memory records")


def run_mlevolve(plan: dict) -> None:
    # Keep the upstream checkout and historical configs unchanged. Patch only
    # this process's configuration loader and require its online memory to work.
    repository = Path(plan["mlevolve_repository"])
    sys.path.insert(0, str(repository))
    os.chdir(repository)
    spec = importlib.util.spec_from_file_location("comparison_mlevolve_run", repository / "run.py")
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load the local MLEvolve checkout")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from config import prep_cfg
    from omegaconf import OmegaConf

    native = OmegaConf.load(repository / "config" / "config.yaml")
    overrides = mlevolve_overrides(plan, OmegaConf.to_container(native))
    (Path(plan["trial_dir"]) / "mlevolve_overrides.json").write_text(
        json.dumps(overrides, indent=2) + "\n", encoding="utf-8"
    )
    cfg = OmegaConf.merge(native, overrides)
    module.load_cfg = lambda: prep_cfg(cfg)
    original_agent = module.Agent

    class RequireOnlineMemory(original_agent):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            require_fresh_online_memory(self.global_memory)

    module.Agent = RequireOnlineMemory
    module.run()


def run_child(plan_path: Path) -> None:
    import psutil

    plan = read_json(plan_path)
    settings = plan["settings"]
    # Apply affinity before importing either system or any training libraries.
    psutil.Process().cpu_affinity(settings["cpu_ids"])
    random.seed(settings["seed"])
    if plan["system"] == "graphevolve":
        run_graph(plan)
    elif plan["system"] == "mlevolve":
        run_mlevolve(plan)
    else:
        raise ValueError("Unknown comparison system")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preparation = commands.add_parser("prepare", help="Write plans only; never call an LLM or launch a trial")
    preparation.add_argument("--profile", type=Path, default=ROOT / "comparison_5h.json")
    preparation.add_argument("--output", type=Path, required=True)
    running = commands.add_parser("run", help="Inspect a plan; --execute explicitly starts one trial")
    running.add_argument("plan", type=Path)
    running.add_argument("--execute", action="store_true")
    child = commands.add_parser("_child", help=argparse.SUPPRESS)
    child.add_argument("plan", type=Path)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        for path in prepare(args.profile.resolve(), args.output.resolve()):
            print(f"Prepared, not started: {path}")
    elif args.command == "run":
        if args.execute:
            print(json.dumps(execute(args.plan.resolve()), indent=2))
        else:
            plan = read_json(args.plan)
            print(json.dumps({
                "started": False, "system": plan["system"], "task": plan["task"],
                "settings": plan["settings"],
            }, indent=2))
    else:
        run_child(args.plan.resolve())


if __name__ == "__main__":
    main()
