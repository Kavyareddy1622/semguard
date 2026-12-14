"""Why do baselines reject CORRECT repairs, and which WRONG repairs does SemGuard still accept?
  python scripts/diagnose_baselines.py          # 10 dev seeds per scenario (about 3-5 minutes)
  python scripts/diagnose_baselines.py 20"""
import re, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import warnings; warnings.filterwarnings("ignore")
from harness.config import load_config
from scenarios.data_loading import load_taxi
from scenarios.generators import build_instance
from proposers.oracle import OracleProposer
from gates import make_gates

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
cfg = load_config(); base = load_taxi(cfg)
gates = make_gates(["B2", "B3", "B4", "SemGuard"], cfg); sg = gates[-1]
good, bad = OracleProposer(1.0, 0), OracleProposer(0.0, 0)
why = {g.name: Counter() for g in gates}; flagged = Counter(); leaks = []; n = 0
for sid in ["D1", "D2", "D3", "D4", "D5", "D6"]:          # D7/D8 excluded: their rejections are expected
    for seed in range(cfg["grid"]["dev_seed_start"], cfg["grid"]["dev_seed_start"] + N):
        inst = build_instance(sid, base, seed, **cfg["instance"]); n += 1
        rep = good.propose(inst)
        for g in gates:
            d = g.decide(rep, inst.drifted_df, inst.history)
            if d.action != "accept":
                flagged[g.name] += 1
                key = re.sub(r"\d+(\.\d+)?%", "#%", re.sub(r"\s*\(.*?\)", "", d.reason))[:80]
                why[g.name][key] += 1
        w = bad.propose(inst)
        if sg.decide(w, inst.drifted_df, inst.history).action == "accept":
            leaks.append((sid, {k: v for k, v in inst.params.items() if k in ("column", "factor", "variant", "col_a", "col_b", "offset_hours")}, w.template, str(w.params)[:90]))
    print(f"  {sid} done", flush=True)
print(f"\n=== CORRECT repairs rejected, out of {n} instances (same clean data every time, so these are false alarms) ===")
for g in why:
    print(f"\n{g}: {flagged[g]}/{n} rejected")
    for k, v in why[g].most_common(8):
        print(f"   {v:3d} x {k}")
print(f"\n=== WRONG repairs SemGuard still ACCEPTED: {len(leaks)}/{n} ===")
for l in leaks:
    print("  ", l)
