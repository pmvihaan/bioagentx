"""Usage: python examples\\summarize_runs.py <folder containing run folders>  (shows stage timings and failure reasons)"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
for d in sorted(p for p in root.iterdir() if (p / "run_state.json").exists()):
    s = json.loads((d / "run_state.json").read_text(encoding="utf-8"))
    print(f"\n== {d.name}: {s['status']}")
    print("   stages:", s["stage_status"])
    for h in s["history"]:
        print(f"   {h['agent']:<10} {h['status']:<7} {h['duration_s']:6.1f}s")
    for e in s["errors"]:
        print("   ERROR:", e)
    ex = s.get("execution")
    if ex and ex["status"] != "success":
        print("   failed step:", ex["failed_step"])
        print("   ", (ex["traceback"] or ex["stderr"] or "")[-400:].replace("\n", "\n    "))
    v = s.get("validation")
    if v:
        print("   validation problems:", [(c["name"], c["status"], c["detail"]) for c in v["checks"] if c["status"] != "pass"])
