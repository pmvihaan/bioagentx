"""Automatic run names: <dataset>_<data state>_run<NN>[_<outcome>], e.g. pbmc3k_raw_run02_8-clusters."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

STATE_TAG = {"raw_counts": "raw", "normalized": "norm", "log_normalized": "lognorm", "scaled": "scaled", "unknown": "unknown"}


def slugify(text: str | None, max_len: int = 40) -> str:
    """Lower-case ASCII letters, digits and single hyphens only; safe for any filesystem and never a path."""
    t = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode()
    t = re.sub(r"[^a-zA-Z0-9]+", "-", t).strip("-").lower()
    return t[:max_len].strip("-")


def next_run_number(root: Path, base: str) -> int:
    """1 + the highest existing run number for this base (outcome suffixes are ignored)."""
    pat = re.compile(rf"^{re.escape(base)}_run(\d+)(?:_|$)")
    root = Path(root)
    nums = [int(m.group(1)) for p in (root.iterdir() if root.exists() else []) if p.is_dir() and (m := pat.match(p.name))]
    return max(nums, default=0) + 1


def auto_folder(root: Path, dataset_stem: str, state_tag: str | None = None) -> str:
    base = "_".join(x for x in (slugify(dataset_stem) or "run", state_tag) if x)
    return f"{base}_run{next_run_number(root, base):02d}"


def finish_suffix(status: str, clusters: int | None) -> str | None:
    if status == "completed":
        return f"{clusters}-clusters" if clusters else None
    return {"failed": "failed", "needs_input": "needs-input"}.get(status)


def unique_name(root: Path, name: str) -> str:
    candidate, i = name, 2
    while (Path(root) / candidate).exists():
        candidate, i = f"{name}-{i}", i + 1
    return candidate
