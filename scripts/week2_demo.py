"""WEEK 2 GATE (Dec 10): six invariant families + drift detector on >=4 scenarios x >=4 gates.

  python scripts/week2_demo.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from harness.config import load_config
from harness.runner import evaluate_repair
from harness.metrics import summarize
from scenarios.data_loading import load_taxi
from scenarios.generators import build_instance, validate_instance
from invariants.miner import mine_invariants
from invariants.joint import JointTest
from proposers.oracle import OracleProposer
from gates import make_gates

PAPER_FAMILIES = ["range", "ordering", "arithmetic", "fd", "rankcorr", "null_profile"]
GATES = ["B0", "B2", "B3", "B4", "SemGuard"]
SCENARIOS = ["D1", "D4", "D5", "D7"]

pd.set_option("display.width", 220, "display.max_colwidth", 80)
cfg = load_config()
base = load_taxi(cfg)
inst0 = build_instance("D1", base, seed=cfg["seed"], **cfg["instance"])
invs = mine_invariants(inst0.history, cfg)
joint = JointTest.fit(inst0.history, cfg)
counts = {f: sum(i.family == f for i in invs) for f in ["dtype", *PAPER_FAMILIES]}
print("=== Six paper families (plus dtype as schema) ===")
print(counts)
print(f"joint category-numeric pairs: {len(joint.pairs)}")
for line in joint.describe()[:8]:
    print("  ", line)
print("arithmetic:")
for i in invs:
    if i.family == "arithmetic":
        print("  ", i.describe())
print("rankcorr (first 5):")
for i in [x for x in invs if x.family == "rankcorr"][:5]:
    print("  ", i.describe())
print("fd (first 5):")
for i in [x for x in invs if x.family == "fd"][:5]:
    print("  ", i.describe())
print()

gates = make_gates(GATES, cfg)
rows = []
print("=== Ground truth + gates (correct vs wrong oracle repair) ===")
for sid in SCENARIOS:
    inst = build_instance(sid, base, seed=cfg["seed"], **cfg["instance"])
    ok = validate_instance(inst)
    print(f"{sid}  det={inst.det_class}  ground_truth={ok}  params={ {k: v for k, v in inst.params.items() if k != 'parts'} }")
    if not ok:
        raise SystemExit(f"ground truth failed for {sid}")
    for p, label in [(1.0, "CORRECT"), (0.0, "WRONG")]:
        rep = OracleProposer(p, 0).propose(inst)
        part = evaluate_repair(inst, rep, gates)
        for r in part:
            r["repair"] = label
        rows += part
        brief = pd.DataFrame(part)[["gate", "action", "reason"]]
        print(f"  {label} {rep.template}:")
        print(brief.to_string(index=False))
    print()

df = pd.DataFrame(rows)
print("=== SCR / FPR on this demo slice (lower is better) ===")
print(summarize(df, by=("gate",)).round(3).to_string(index=False))
print("\nWeek 2 demo done. Next: python scripts/run_grid.py --n 5 --workers 4")
