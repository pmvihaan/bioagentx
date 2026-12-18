import textwrap

from bioagentx.execution import LocalRunner
from bioagentx.schemas import ExecutionRequest


def run(tmp_path, code, timeout=20):
    ds = tmp_path / "d.h5ad"
    ds.write_text("x")
    req = ExecutionRequest(code=textwrap.dedent(code), dataset_path=str(ds), results_dir=str(tmp_path / "out"),
                           timeout_s=timeout)
    return LocalRunner().execute(req)


OK = '''
import argparse, pathlib
p = argparse.ArgumentParser(); p.add_argument("--dataset"); p.add_argument("--results-dir"); a = p.parse_args()
print("[BIOAGENTX-STEP] s1 load START", flush=True)
(pathlib.Path(a.results_dir) / "out.csv").write_text("a,b")
print("[BIOAGENTX-STEP] s1 load DONE", flush=True)
'''


def test_success_captures_outputs_and_versions(tmp_path):
    r = run(tmp_path, OK)
    assert r.status == "success" and r.exit_code == 0 and r.completed_steps == ["s1"]
    assert r.output_files == ["out.csv"] and "python" in r.package_versions and r.traceback is None


def test_failure_captures_traceback_and_failed_step(tmp_path):
    r = run(tmp_path, '''
        import sys
        print("[BIOAGENTX-STEP] s1 a START", flush=True); print("[BIOAGENTX-STEP] s1 a DONE", flush=True)
        print("[BIOAGENTX-STEP] s2 b START", flush=True)
        raise ValueError("boom")
    ''')
    assert r.status == "failure" and r.exit_code == 1 and r.failed_step == "s2" and r.completed_steps == ["s1"]
    assert "ValueError: boom" in r.traceback


def test_timeout(tmp_path):
    r = run(tmp_path, 'import time\nprint("[BIOAGENTX-STEP] s1 a START", flush=True)\ntime.sleep(30)', timeout=1)
    assert r.status == "timeout" and r.failed_step == "s1"


def test_missing_dataset_reported_as_failure(tmp_path):
    req = ExecutionRequest(code="print(1)", dataset_path=str(tmp_path / "nope.h5ad"), results_dir=str(tmp_path / "o"))
    r = LocalRunner().execute(req)
    assert r.status == "failure" and "dataset not found" in r.stderr
