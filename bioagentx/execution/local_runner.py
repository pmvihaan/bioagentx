"""Local subprocess execution of generated workflows.

Isolation is limited: separate process, minimal environment, cwd = results dir, wall-clock timeout and
optional memory/CPU rlimits (POSIX). It is NOT a filesystem sandbox; run untrusted code in a container.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
from importlib import metadata
from pathlib import Path

from ..schemas import ExecutionRequest, ExecutionResult

_STEP = re.compile(r"^\[BIOAGENTX-STEP\] (\S+) (\S+) (START|DONE|FAILED)$", re.M)
_PKGS = ["scanpy", "anndata", "numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "igraph", "statsmodels"]


def package_versions() -> dict[str, str]:
    out = {"python": sys.version.split()[0]}
    for p in _PKGS:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return out


class LocalRunner:
    def __init__(self, *, python: str | None = None, memory_limit_mb: int | None = None):
        self.python = python or sys.executable
        self.memory_limit_mb = memory_limit_mb

    def _preexec(self):
        if self.memory_limit_mb is None or os.name != "posix":
            return None
        import resource

        limit = self.memory_limit_mb * 1024 * 1024

        def apply():
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        return apply

    def execute(self, request: ExecutionRequest) -> ExecutionResult:
        results_dir = Path(request.results_dir).resolve()
        results_dir.mkdir(parents=True, exist_ok=True)
        dataset = Path(request.dataset_path).resolve()
        if not dataset.exists():
            return ExecutionResult(status="failure", stderr=f"dataset not found: {dataset}",
                                   package_versions=package_versions())
        script = results_dir / "workflow.py"
        script.write_text(request.code, encoding="utf-8")
        scratch = tempfile.mkdtemp(prefix="bioagentx_")  # keeps caches out of the results dir
        env = {"PATH": os.environ.get("PATH", ""), "MPLBACKEND": "Agg", "PYTHONHASHSEED": "0",
               "HOME": scratch, "MPLCONFIGDIR": scratch, "PYTHONUNBUFFERED": "1"}
        if os.name == "nt":  # Windows needs these for Winsock, DLL loading and temp files
            for key in ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP"):
                if key in os.environ:
                    env[key] = os.environ[key]
            env["USERPROFILE"] = scratch
        cmd = [self.python, str(script), "--dataset", str(dataset), "--results-dir", str(results_dir)]
        t0 = time.monotonic()
        try:
            proc = subprocess.run(cmd, cwd=results_dir, env=env, capture_output=True, text=True,
                                  timeout=request.timeout_s, preexec_fn=self._preexec())
            status, code, out, err = ("success" if proc.returncode == 0 else "failure"), proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as exc:
            status, code = "timeout", None
            out = (exc.stdout or b"").decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err = (exc.stderr or b"").decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        duration = time.monotonic() - t0

        events = _STEP.findall(out)
        done = [s for s, _t, ev in events if ev == "DONE"]
        failed = next((s for s, _t, ev in events if ev == "FAILED"), None)
        if failed is None and status != "success":  # crash/timeout mid-step: last START without DONE
            started = [s for s, _t, ev in events if ev == "START"]
            failed = next((s for s in reversed(started) if s not in done), None)
        tb = err if status == "failure" and "Traceback (most recent call last)" in err else None
        files = sorted(str(p.relative_to(results_dir)) for p in results_dir.rglob("*")
                       if p.is_file() and p.name != "workflow.py")
        return ExecutionResult(status=status, exit_code=code, stdout=out, stderr=err, traceback=tb,
                               failed_step=failed, completed_steps=done, duration_s=duration,
                               output_files=files, package_versions=package_versions())
