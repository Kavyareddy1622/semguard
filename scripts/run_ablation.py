"""Week 3, task 4: ablations of SemGuard. Each variant removes ONE component; everything else is unchanged and all variants
see the same proposals. Mining is shared through the cache, so this is cheap.
  python scripts/run_ablation.py --split dev --n 20 --workers 4
  python scripts/run_ablation.py --split test --n 200 --workers 4        # after thresholds are frozen"""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import warnings; warnings.filterwarnings("ignore")
import pandas as pd
from harness.config import ROOT, load_config
from harness.metrics import summarize, wrong_accept_rate, correct_blocked_rate
from harness.runner import evaluate_repair
from proposers.oracle import OracleProposer
from scenarios.data_loading import load_taxi
from scenarios.generators import ALL_SCENARIOS, build_instance
from gates.semguard import SemGuardGate

FAMILIES = ["dtype", "range", "null_profile", "ordering", "arithmetic", "fd", "rankcorr", "scale"]


def variants(cfg):
    v = {"SemGuard (full)": SemGuardGate(cfg, name="SemGuard (full)"),
         "- joint test": SemGuardGate(cfg, use_joint=False, name="- joint test"),
         "- metamorphic": SemGuardGate(cfg, use_metamorphic=False, name="- metamorphic"),
         "- stability check": SemGuardGate(cfg, use_stability=False, name="- stability check"),
         "- history health": SemGuardGate(cfg, use_history_health=False, name="- history health"),
         "joint test only": SemGuardGate(cfg, families=[], use_metamorphic=False, name="joint test only"),
         "invariants only": SemGuardGate(cfg, use_joint=False, use_metamorphic=False, name="invariants only")}
    for f in FAMILIES:
        v[f"- {f}"] = SemGuardGate(cfg, families=[x for x in FAMILIES if x != f], name=f"- {f}")
    return list(v.values())


_BASE = None


def task(args):
    global _BASE
    sid, seed, split, cfg, ps = args
    _BASE = _BASE if _BASE is not None else load_taxi(cfg)
    inst = build_instance(sid, _BASE, seed, **cfg["instance"]); gates = variants(cfg); rows, cache = [], {}
    for p in ps:
        prop = OracleProposer(p, cfg["seed"]); rep = prop.propose(inst)
        key = json.dumps({"t": rep.template, "p": rep.params}, sort_keys=True, default=str)
        if key not in cache:                                    # NB: setdefault(key, evaluate_repair(...)) would evaluate eagerly and defeat the cache
            cache[key] = evaluate_repair(inst, rep, gates)
        rows += [{**r, "split": split, "seed": seed, "proposer": prop.name} for r in cache[key]]
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--split", choices=["dev", "test"], default="dev"); ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--workers", type=int, default=1); ap.add_argument("--out", default=None); a = ap.parse_args()
    cfg = load_config(); start = cfg["grid"]["dev_seed_start"] if a.split == "dev" else cfg["grid"]["test_seed_start"]
    tasks = [(s, start + i, a.split, cfg, cfg["grid"]["proposer_ps"]) for s in ALL_SCENARIOS for i in range(a.n)]
    rows = []
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            for k, r in enumerate(ex.map(task, tasks), 1):
                rows += r
                if k % 20 == 0: print(f"  {k}/{len(tasks)}", flush=True)
    else:
        for k, t in enumerate(tasks, 1):
            rows += task(t)
    df = pd.DataFrame(rows); out = ROOT / (a.out or f"results/ablation_{a.split}.csv"); out.parent.mkdir(exist_ok=True); df.to_csv(out, index=False)
    s = summarize(df, by=("gate",)).set_index("gate"); full = s.loc["SemGuard (full)"]
    s["dWrongAccept"] = s["WrongAccept"] - full["WrongAccept"]; s["dCorrectBlocked"] = s["CorrectBlocked"] - full["CorrectBlocked"]
    pd.set_option("display.width", 200)
    print(f"\nAblation ({a.split} split, {df.groupby(['scenario','seed']).ngroups} instances). Positive d = worse than the full gate.\n")
    print(s[["WrongAccept", "CorrectBlocked", "dWrongAccept", "dCorrectBlocked"]].round(3).to_string())
    print("\nWrongAccept by scenario:"); print(df.groupby(["scenario", "gate"]).apply(wrong_accept_rate, include_groups=False).unstack("gate").round(2).to_string())
    print(f"\nWrote {out}")
