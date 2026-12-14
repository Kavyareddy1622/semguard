"""Experiment grid. Results are written to the CSV as they arrive, so a crash never loses the run; add --resume to continue.
  python scripts/run_grid.py                                    # dev split, all 8 scenarios, 7 gates, 20 seeds
  python scripts/run_grid.py --split test --n 200 --workers 4   # the final test run (seeds from 1000); start AFTER thresholds are frozen
  python scripts/run_grid.py --split test --n 200 --workers 4 --resume --out results/results_test.csv"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harness.config import ROOT
from harness.grid import run_grid
from harness.metrics import summarize
from scenarios.generators import ALL_SCENARIOS
from gates import GATE_CLASSES

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="+", default=ALL_SCENARIOS)
    ap.add_argument("--gates", nargs="+", default=list(GATE_CLASSES))
    ap.add_argument("--n", type=int, default=20, help="instances per scenario")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--seed-start", type=int, default=None, help="override the first seed of the split")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--resume", action="store_true", help="skip instances already present in --out")
    ap.add_argument("--out", default=None, help="default: results/results.csv (dev) or results/results_test.csv (test)")
    a = ap.parse_args()
    out = ROOT / (a.out or ("results/results.csv" if a.split == "dev" else "results/results_test.csv"))
    df = run_grid(a.scenarios, a.n, a.split, a.gates, workers=a.workers, out_path=out, resume=a.resume, seed_start=a.seed_start)
    print(f"\nWrote {out} ({len(df)} rows)")
    if df.attrs.get("failures"):
        print(f"WARNING: {len(df.attrs['failures'])} task(s) failed and are MISSING from the results, e.g. {df.attrs['failures'][0]}")
    print(); print(summarize(df, by=("gate",)).round(3).to_string(index=False))
