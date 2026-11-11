"""Clone a prepared finance task and add optional editable research components."""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source, target = args.prepared.resolve(), args.output.resolve()
    if target.exists() or source == target or source in target.parents:
        raise ValueError("output must be a new directory outside the input task")
    if not (source / "task" / "train.parquet").is_file() or not (source / "private_evaluator").is_dir():
        raise ValueError("input must be a prepared task with an independent evaluator")
    if (source / "task" / "finance_components.py").exists():
        raise ValueError("input already has optional components")

    # Candidate code can access the task files; independent copies prevent a
    # write in one task from silently changing its source through a hard link.
    shutil.copytree(source, target)
    shutil.copy2(Path(__file__).parent / "components" / "finance_components.py",
                 target / "task" / "finance_components.py")
    spec = importlib.util.spec_from_file_location('finance_components', target/'task/finance_components.py')
    components = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(components)
    (target/'task/component_catalog.json').write_text(
        json.dumps(components.component_catalog(), ensure_ascii=False, indent=2), encoding='utf8')
    print(f"Prepared independent task with optional components: {target}")


if __name__ == "__main__":
    main()
