"""WEEK 3: tune thresholds on the DEVELOPMENT split only. Every gate is tuned by the SAME rule, so no baseline is a straw man.

Rule: for each parameter, evaluate a few values with all other parameters at their defaults ("one-at-a-time sensitivity").
  block = P(gate blocks a CORRECT repair), measured on scenarios D1-D7      (D8 has a poisoned history by design)
  leak  = P(gate accepts a WRONG repair),  measured on scenarios D1-D8
Choose the value with the lowest leak among those with block <= budget (default 5%) that do not make D8 behaviour worse than the default; a change must improve leak by >= min_gain,
otherwise the default is kept (do not tune on noise). Then apply all chosen values together, verify the combination, and check the
result on HELD-OUT development seeds. Nothing here touches the test split.

  python scripts/tune_thresholds.py --quick --n 8 --n-holdout 8 --workers 4     # leaner; progress is checkpointed, so it can be stopped and restarted
  python scripts/tune_thresholds.py --n 12 --workers 4 --gates SemGuard B2 B3 B4
Outputs: results/tuning_sensitivity.csv, results/tuned_thresholds.yaml, results/tuning_holdout.csv"""
import argparse, copy, hashlib, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, yaml
from harness.config import ROOT, load_config
from proposers.oracle import OracleProposer
from scenarios.data_loading import load_taxi
from scenarios.generators import ALL_SCENARIOS, build_instance
from gates import make_gates
from harness.safeio import append_csv_safe, read_csv_safe

# (gate, config section, key, candidate values). B1 is not tuned: it is sandbox-bound (3 s per decision) and already blocks 0% of correct repairs.
SPECS = [
    ("SemGuard", "joint", "alpha", [0.05, 0.01, 0.001]), ("SemGuard", "joint", "delta", [0.15, 0.30, 0.45]),
    ("SemGuard", "joint", "tau", [0.05, 0.10, 0.20]), ("SemGuard", "joint", "perm_delta", [0.15, 0.25, 0.40]),
    ("SemGuard", "miner", "range_slack", [0.02, 0.05, 0.10]), ("SemGuard", "miner", "scale_rel_tol", [0.15, 0.25, 0.40]),
    ("SemGuard", "miner", "rank_min_tol", [0.05, 0.10, 0.20]), ("SemGuard", "miner", "fd_min_conf", [0.95, 0.97, 0.99]),
    ("SemGuard", "miner", "arithmetic_min_support", [0.60, 0.70, 0.80]), ("SemGuard", "miner", "stability_train_frac", [0.25, 0.5, 0.75]),
    ("SemGuard", "semguard", "use_stability", [True, False]),
    ("SemGuard", "semguard", "history_max_q90_ratio", [3.0, 5.0, 10.0, 30.0]),
    ("B2", "b2", "ks_stat_threshold", [0.10, 0.20, 0.30]), ("B2", "b2", "psi_reject", [0.10, 0.25, 0.50]), ("B2", "b2", "psi_escalate", [0.05, 0.10, 0.20]),
    ("B3", "b3", "range_slack", [0.0, 0.05, 0.20]), ("B3", "b3", "max_outside", [0.001, 0.005, 0.02]), ("B3", "b3", "max_unseen", [0.001, 0.005, 0.02]),
    ("B4", "b4", "mean_z", [3.0, 4.0, 6.0, 8.0]), ("B4", "b4", "std_factor", [1.25, 1.5, 2.0, 3.0]),
    ("B4", "b4", "cat_z", [3.0, 4.0, 6.0]), ("B4", "b4", "cat_floor", [0.005, 0.01, 0.03]),
]
# --quick keeps the parameters that matter most. Dropped: perm_delta, fd_min_conf, arithmetic_min_support (only ONE arithmetic rule and no FD is mined),
# stability_train_frac and use_stability (covered by the ablation). SemGuard dominates the cost: every miner value re-mines the history.
QUICK = {("joint", "alpha"), ("joint", "delta"), ("joint", "tau"), ("miner", "range_slack"), ("miner", "scale_rel_tol"), ("miner", "rank_min_tol"),
         ("semguard", "history_max_q90_ratio"), ("b2", "ks_stat_threshold"), ("b2", "psi_reject"), ("b3", "max_outside"), ("b3", "range_slack"),
         ("b4", "mean_z"), ("b4", "std_factor")}
_BASE = None


def with_overrides(cfg, over):
    c = copy.deepcopy(cfg)
    for (sec, key), val in over.items():
        c[sec][key] = val
    return c


def eval_instance(args):
    """One instance, many configurations: returns the gate's action on the correct and on the wrong repair for every configuration."""
    global _BASE
    sid, seed, plan, cfg = args
    _BASE = _BASE if _BASE is not None else load_taxi(cfg)
    inst = build_instance(sid, _BASE, seed, **cfg["instance"])
    good, bad = inst.intended_repair, OracleProposer(0.0, cfg["seed"]).propose(inst)
    out = []
    for label, gate, over in plan:
        g = make_gates([gate], with_overrides(cfg, over))[0]
        out.append(dict(label=label, gate=gate, scenario=sid, seed=seed,
                        on_correct=g.decide(good, inst.drifted_df, inst.history).action, on_wrong=g.decide(bad, inst.drifted_df, inst.history).action))
    return out


def run_plan(plan, scenarios, seeds, cfg, workers, ckpt=None):
    """Evaluate `plan` on every (scenario, seed). With `ckpt`, finished instances are appended to a CSV as they complete and skipped on a restart."""
    sig = hashlib.md5(json.dumps([[l, g, sorted((f"{a}.{b}", str(v)) for (a, b), v in o.items())] for l, g, o in plan]).encode()).hexdigest()[:12]   # configurations only; (scenario, seed) are the row keys
    rows, done = [], set()
    if ckpt and Path(ckpt).exists():
        prior = read_csv_safe(ckpt); prior = prior[prior.sig == sig]
        done = set(zip(prior.scenario, prior.seed)); rows = prior.drop(columns="sig").to_dict("records")
        if done:
            print(f"    resuming: {len(done)} instances already finished", flush=True)
    tasks = [(s, sd, plan, cfg) for s in scenarios for sd in seeds if (s, sd) not in done]
    t0 = time.time()

    def collect(k, r):
        rows.extend(r)
        if ckpt:
            append_csv_safe(pd.DataFrame(r).assign(sig=sig), ckpt)
        if k % 5 == 0 or k == len(tasks):
            el = time.time() - t0
            print(f"    {k}/{len(tasks)} instances ({el:.0f}s elapsed, about {el / k * (len(tasks) - k):.0f}s left)", flush=True)

    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            for k, r in enumerate(ex.map(eval_instance, tasks), 1):
                collect(k, r)
    else:
        for k, t in enumerate(tasks, 1):
            collect(k, eval_instance(t))
    return pd.DataFrame(rows)


def metrics(df):
    g = df.groupby("label")
    res = []
    for label, d in g:
        c = d[d.scenario != "D8"]
        res.append(dict(label=label, gate=d.gate.iloc[0], block=(c.on_correct != "accept").mean(), leak=(d.on_wrong == "accept").mean(),
                        block_D8=(d[d.scenario == "D8"].on_correct != "accept").mean(), n=d.groupby(["scenario", "seed"]).ngroups))
    return pd.DataFrame(res).set_index("label")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12, help="instances per scenario for tuning (seeds from --seed-start)")
    ap.add_argument("--seed-start", type=int, default=20); ap.add_argument("--holdout-start", type=int, default=60)
    ap.add_argument("--n-holdout", type=int, default=12); ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--gates", nargs="+", default=["SemGuard", "B2", "B3", "B4"])
    ap.add_argument("--budget", type=float, default=0.05, help="maximum allowed block rate on correct repairs (D1-D7)")
    ap.add_argument("--min-gain", type=float, default=0.01, help="minimum leak improvement needed to move away from the default")
    ap.add_argument("--quick", action="store_true", help="tune only the parameters that matter most (about 40 percent of the full cost)")
    ap.add_argument("--fresh", action="store_true", help="ignore and delete earlier checkpoints")
    a = ap.parse_args()
    cfg = load_config()
    assert a.seed_start >= cfg["grid"]["dev_seed_start"] and a.holdout_start + a.n_holdout <= cfg["grid"]["test_seed_start"], "tuning must stay in the dev split"
    seeds, hold = range(a.seed_start, a.seed_start + a.n), range(a.holdout_start, a.holdout_start + a.n_holdout)
    specs = [s for s in SPECS if s[0] in a.gates and (not a.quick or (s[1], s[2]) in QUICK)]
    out_dir = ROOT / "results"; out_dir.mkdir(exist_ok=True)
    ck = {k: out_dir / f"tuning_ckpt_{k}.csv" for k in ("phase1", "phase2", "phase3")}
    if a.fresh:
        for f in ck.values():
            f.unlink(missing_ok=True)
    # ---- phase 1: one-at-a-time sensitivity
    plan = [(f"{g}|default", g, {}) for g in a.gates]
    for g, sec, key, vals in specs:
        for v in vals:
            if v != cfg[sec][key]:
                plan.append((f"{g}|{sec}.{key}={v}", g, {(sec, key): v}))
    print(f"Phase 1: {len(plan)} configurations x {len(ALL_SCENARIOS) * a.n} instances (dev seeds {seeds.start}-{seeds.stop - 1})", flush=True)
    m1 = metrics(run_plan(plan, ALL_SCENARIOS, seeds, cfg, a.workers, ck["phase1"]))
    # ---- choose per parameter
    chosen, rows = {g: {} for g in a.gates}, []
    for g, sec, key, vals in specs:
        dflt = cfg[sec][key]; cand = []
        for v in vals:
            lab = f"{g}|default" if v == dflt else f"{g}|{sec}.{key}={v}"
            cand.append(dict(gate=g, param=f"{sec}.{key}", value=v, is_default=v == dflt, **m1.loc[lab, ["block", "leak", "block_D8"]].to_dict()))
        d = next(c for c in cand if c["is_default"])
        d8_limit = max(a.budget, d["block_D8"] + 0.02)          # a parameter may not make contaminated-history behaviour worse than the default
        ok_ = lambda c: c["block"] <= a.budget + 1e-9 and c["block_D8"] <= d8_limit + 1e-9
        feas = [c for c in cand if ok_(c)]
        pool = feas if feas else [min(cand, key=lambda c: (c["block"], c["leak"]))]
        best = min(pool, key=lambda c: (c["leak"], not c["is_default"]))
        gain = d["leak"] - best["leak"]
        move = (not best["is_default"]) and (gain >= a.min_gain or not ok_(d))
        for c in cand:
            c["chosen"] = move and c is best or (not move and c["is_default"])
        if move:
            chosen[g][(sec, key)] = best["value"]
        rows += cand
    sens = pd.DataFrame(rows); sens.to_csv(out_dir / "tuning_sensitivity.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n== Phase 1: sensitivity (block = correct repairs blocked, leak = wrong repairs accepted) ==")
    print(sens.assign(value=sens.value.astype(str)).round(3).to_string(index=False))
    # ---- phase 2: verify the combination per gate
    plan2 = [(f"{g}|combined", g, dict(ch)) for g, ch in chosen.items() if ch]
    adopted = {g: {} for g in a.gates}
    if plan2:
        print("\nPhase 2: verifying combined configurations", flush=True)
        m2 = metrics(run_plan(plan2, ALL_SCENARIOS, seeds, cfg, a.workers, ck["phase2"]))
        for g, ch in chosen.items():
            if not ch:
                continue
            comb, dflt = m2.loc[f"{g}|combined"], m1.loc[f"{g}|default"]
            ok = (comb.block <= a.budget + 1e-9 or comb.block < dflt.block) and comb.leak <= dflt.leak + 1e-9
            if ok:
                adopted[g] = ch
            else:                                           # fall back to the single best change that was feasible
                singles = sorted(((m1.loc[f"{g}|{s}.{k}={v}"].leak, (s, k), v) for (s, k), v in ch.items()
                                  if m1.loc[f"{g}|{s}.{k}={v}"].block <= a.budget + 1e-9), key=lambda t: t[0])
                adopted[g] = {singles[0][1]: singles[0][2]} if singles else {}
            print(f"  {g}: combined block={comb.block:.3f} leak={comb.leak:.3f} vs default block={dflt.block:.3f} leak={dflt.leak:.3f} -> "
                  f"{'adopt combination' if ok else 'fallback: ' + str(adopted[g] or 'defaults')}")
    # ---- phase 3: held-out development seeds
    plan3 = [(f"{g}|default", g, {}) for g in a.gates] + [(f"{g}|tuned", g, dict(ov)) for g, ov in adopted.items() if ov]
    print(f"\nPhase 3: held-out dev seeds {hold.start}-{hold.stop - 1}", flush=True)
    m3 = metrics(run_plan(plan3, ALL_SCENARIOS, hold, cfg, a.workers, ck["phase3"])); m3.to_csv(out_dir / "tuning_holdout.csv")
    print("\n== Held-out check (default vs tuned) =="); print(m3[["gate", "block", "leak", "block_D8", "n"]].round(3).to_string())
    for g, ov in adopted.items():                           # never keep a tuned config that is worse on held-out data
        if ov and f"{g}|tuned" in m3.index:
            t, d = m3.loc[f"{g}|tuned"], m3.loc[f"{g}|default"]
            if t.leak > d.leak + 0.02 or (t.block > a.budget and t.block > d.block):
                print(f"  {g}: tuned config is WORSE on held-out seeds -> keeping defaults"); adopted[g] = {}
    snippet = {}
    for g, ov in adopted.items():
        for (sec, key), v in ov.items():
            snippet.setdefault(sec, {})[key] = v
    (out_dir / "tuned_thresholds.yaml").write_text(yaml.safe_dump(snippet, sort_keys=False))
    print("\n== Copy these values into config.yaml (only what changed), commit, and FREEZE on 14 Dec ==")
    print(yaml.safe_dump(snippet, sort_keys=False) if snippet else "(no changes: the defaults were kept)")


if __name__ == "__main__":
    main()
