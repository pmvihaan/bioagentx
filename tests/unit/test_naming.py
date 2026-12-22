import re

import pytest

from bioagentx.orchestrator.naming import auto_folder, finish_suffix, next_run_number, slugify, unique_name


@pytest.mark.parametrize("raw,expected", [
    ("pbmc3k_processed", "pbmc3k-processed"), ("Human PBMC clustering", "human-pbmc-clustering"),
    ("../../etc/passwd", "etc-passwd"), ("C:\\Windows\\System32", "c-windows-system32"),
    ("Caf\u00e9", "cafe"), ("", ""), (None, ""), ("\u2014\u2014", ""),
])
def test_slugify_is_safe_and_readable(raw, expected):
    assert slugify(raw) == expected


def test_slugify_length_and_charset():
    s = slugify("a" * 200 + " tail")
    assert len(s) <= 40 and re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", s)


def test_run_numbers_increment_per_dataset_and_state_and_ignore_outcome_suffixes(tmp_path):
    assert auto_folder(tmp_path, "pbmc3k", "raw") == "pbmc3k_raw_run01"
    for d in ["pbmc3k_raw_run01_8-clusters", "pbmc3k_raw_run02_failed", "pbmc3k_scaled_run01", "other_raw_run07"]:
        (tmp_path / d).mkdir()
    assert next_run_number(tmp_path, "pbmc3k_raw") == 3
    assert auto_folder(tmp_path, "pbmc3k", "raw") == "pbmc3k_raw_run03"
    assert auto_folder(tmp_path, "pbmc3k", "scaled") == "pbmc3k_scaled_run02"
    assert auto_folder(tmp_path, "paul15 mouse", "raw") == "paul15-mouse_raw_run01"
    assert auto_folder(tmp_path, "", None) == "run_run01"
    (tmp_path / "pbmc3k_raw_run10_x").mkdir()
    assert auto_folder(tmp_path, "pbmc3k", "raw") == "pbmc3k_raw_run11"


def test_finish_suffix():
    assert finish_suffix("completed", 8) == "8-clusters" and finish_suffix("completed", None) is None
    assert finish_suffix("failed", 3) == "failed" and finish_suffix("needs_input", None) == "needs-input"


def test_unique_name(tmp_path):
    (tmp_path / "a").mkdir()
    assert unique_name(tmp_path, "a") == "a-2" and unique_name(tmp_path, "b") == "b"
