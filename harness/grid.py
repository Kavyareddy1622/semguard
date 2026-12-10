"""Experiment grid: scenarios x seeds x proposers x gates -> one row per (instance, proposer, gate)."""
from __future__ import annotations
import time
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from harness.config import load_config
from harness.runner import evaluate_repair
from scenarios.data_loading import load_taxi
from scenarios.generators import build_instance
from proposers.oracle import OracleProposer
from gates import make_gates

_BASE = None


def _base(cfg):
    global _BASE
    if _BASE is None:
        _BASE = load_taxi(cfg)
    return _BASE


def run_task(args) -> list[dict]:
    """One instance: run every proposer and every gate on it (all gates see the same proposal)."""
    scenario, seed, split, cfg, gate_names, ps = args
    inst = build_instance(scenario, _base(cfg), seed, **cfg["instance"])
    gates = make_gates(gate_names, cfg)
    rows = []
    for p in ps:
        proposer = OracleProposer(p, cfg["seed"])
        repair = proposer.propose(inst)
        for r in evaluate_repair(inst, repair, gates):
            rows.append({**r, "split": split, "seed": seed, "det_class": inst.det_class, "proposer": proposer.name,
                         "variant": str(inst.params.get("variant") or inst.params.get("col_a") or "")})
    return rows


def safe_task(args):
    """A failing task must not destroy a long run: return the error instead of raising."""
    try:
        return run_task(args), None
    except Exception as e:
        return [], f"{args[0]} seed={args[1]}: {type(e).__name__}: {e}"


def run_grid(scenarios, n_per_scenario, split="dev", gate_names=None, ps=None, workers=1, cfg=None, progress=True) -> pd.DataFrame:
    cfg = cfg or load_config()
    start = cfg["grid"]["dev_seed_start"] if split == "dev" else cfg["grid"]["test_seed_start"]
    ps = ps or cfg["grid"]["proposer_ps"]
    tasks = [(s, start + i, split, cfg, gate_names, ps) for s in scenarios for i in range(n_per_scenario)]
    rows, failures, t0 = [], [], time.time()

    def collect(k, res):
        r, err = res
        rows.extend(r)
        if err:
            failures.append(err); print(f"  !! task failed: {err}", flush=True)
        if progress and k % 10 == 0:
            print(f"  {k}/{len(tasks)} instances ({time.time() - t0:.0f}s)", flush=True)

    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            for k, res in enumerate(ex.map(safe_task, tasks), 1):
                collect(k, res)
    else:
        for k, t in enumerate(tasks, 1):
            collect(k, safe_task(t))
    if not rows:
        raise RuntimeError("every task failed; first error: " + (failures[0] if failures else "unknown"))
    df = pd.DataFrame(rows)
    df.attrs["failures"] = failures
    return df
