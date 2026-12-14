import json, subprocess, sys
import pandas as pd
from harness.config import ROOT
from harness.grid import run_grid


def test_filters_reasons_and_provenance_tools_run(tmp_path):
    grid = tmp_path / "g.csv"
    df = run_grid(["D1", "D4", "D8"], 2, "test", ["B0", "B3", "SemGuard"], ps=[0.5, 0.9], workers=1, out_path=grid, progress=False)
    out = tmp_path / "t"
    r = subprocess.run([sys.executable, "scripts/analyze_results.py", "--input", str(grid), "--out", str(out), "--boot", "100", "--exclude", "D8"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-500:]
    md = (out / "week4_tables.md").read_text(); assert "D8" not in md.split("\n")[0] and "scenarios: D1,D4" in md
    r = subprocess.run([sys.executable, "scripts/blocked_correct_reasons.py", str(grid), "--exclude-scenarios", "D8"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-500:]
    (ROOT / "results").mkdir(exist_ok=True)
    r = subprocess.run([sys.executable, "scripts/record_provenance.py"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-500:]
    rec = json.loads((ROOT / "results" / "provenance.json").read_text())
    assert rec["config"]["grid"]["test_seed_start"] == 1000 and "libraries" in rec and rec["config_sha256"]
