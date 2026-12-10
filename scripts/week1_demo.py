"""WEEK 1 GATE (Dec 3): one D1 instance through B0, B1, B2 -> three decisions printed."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from interfaces import Repair
from harness.config import load_config
from harness.runner import evaluate_repair
from harness.metrics import summarize
from scenarios.data_loading import load_taxi
from scenarios.generators import build_instance, validate_instance
from gates import week1_gates

pd.set_option("display.width", 200, "display.max_colwidth", 70)
cfg = load_config()
base = load_taxi(cfg)
inst = build_instance("D1", base, seed=cfg["seed"], **cfg["instance"])
print("Ground-truth check (intended repair reproduces clean table):", validate_instance(inst))
print("Drift params:", inst.params, "\n")
gates = week1_gates()
wrong = Repair("unit_scale", {**inst.intended_repair.params, "factor": inst.intended_repair.params["factor"] * 10})
rows = []
for label, rep in [("CORRECT repair", inst.intended_repair), ("WRONG repair (10x off)", wrong)]:
    print(f"=== {label}: {rep} ===")
    r = evaluate_repair(inst, rep, gates)
    for x in r:
        x["repair"] = label
    rows += r
    print(pd.DataFrame(r)[["gate", "action", "reason", "repair_correct", "latency_s"]].to_string(index=False), "\n")
print(summarize(pd.DataFrame(rows)).to_string(index=False))
