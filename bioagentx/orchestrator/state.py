from __future__ import annotations

import uuid
from pathlib import Path

from ..schemas import RunState, RunStatus  # noqa: F401  (re-exported)


def new_state(question: str, dataset_path: str | None, results_root: Path, seed: int = 0) -> RunState:
    task_id = uuid.uuid4().hex[:12]
    return RunState(task_id=task_id, question=question, dataset_path=dataset_path,
                    results_dir=str(Path(results_root) / task_id / "outputs"), seed=seed)
