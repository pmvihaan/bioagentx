from __future__ import annotations

import uuid
from pathlib import Path

from ..schemas import RunState, RunStatus  # noqa: F401  (re-exported)
from .naming import auto_folder, slugify, unique_name


def new_state(question: str, dataset_path: str | None, results_root: Path, seed: int = 0,
              run_name: str | None = None) -> RunState:
    """Initial name: the user's name if given, else <dataset>_run<NN>. The runner refines automatic names later
    (adds the data state after inspection and the outcome at the end)."""
    root = Path(results_root)
    if run_name and slugify(run_name):
        folder, source = unique_name(root, slugify(run_name)), "user"
    else:
        folder, source = auto_folder(root, Path(dataset_path).stem if dataset_path else ""), "auto"
    return RunState(task_id=uuid.uuid4().hex[:12], question=question, dataset_path=dataset_path, seed=seed,
                    run_name=folder, run_name_source=source, run_folder=folder,
                    results_dir=str(root / folder / "outputs"))
