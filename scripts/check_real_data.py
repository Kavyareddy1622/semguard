import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harness.config import load_config
from scenarios.data_loading import load_taxi
from scenarios.generators import build_instance, validate_instance
from invariants.cache import get_models
from invariants.miner import violations

cfg = load_config()
base = load_taxi(cfg, allow_synthetic=False)
print(base.dtypes.to_string()); print(base.isna().mean().round(3).to_string())

N, bad, false_alarm, t0 = 20, 0, 0, time.time()
detected = {"D1": 0, "D2": 0, "D3": 0}
for seed in range(N):
    invs = None
    for sid in detected:
        inst = build_instance(sid, base, seed, **cfg["instance"])
        if not validate_instance(inst):
            bad += 1; print("GROUND TRUTH FAIL", sid, seed)
        if invs is None:                       # D1-D3 share the same history for a given seed: mine it once
            invs, joint = get_models(inst.history, cfg)
            false_alarm += bool(violations(invs, inst.clean_df)) or bool(joint.check(inst.clean_df))
        detected[sid] += bool(violations(invs, inst.drifted_df)) or bool(joint.check(inst.drifted_df))
    print(f"  seed {seed + 1}/{N} done ({time.time() - t0:.0f}s)", flush=True)
print(f"ground-truth failures: {bad}/{3*N}")
print(f"miner false alarms on CLEAN batches: {false_alarm}/{N}")
print("drift detected by invariants + joint test:", {k: f'{v}/{N}' for k, v in detected.items()})
print("arithmetic invariants mined:", [i.describe() for i in invs if i.family == 'arithmetic'])
print("joint pairs:", joint.describe())
print("invariants per family:", {f: sum(i.family == f for i in invs) for f in sorted({i.family for i in invs})})
