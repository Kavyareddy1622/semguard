"""Experiment grid: scenarios x seeds x proposers x gates -> one row per (instance, proposer, gate).
Features: gates are run once per UNIQUE repair per instance (the oracle's wrong repair is the same for every accuracy level),
results are appended to the CSV as they arrive, and a run can be resumed after a crash."""
from __future__ import annotations
import json, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd
from harness.config import load_config
from harness.runner import evaluate_repair
from scenarios.data_loading import load_taxi
from scenarios.generators import build_instance
from proposers.oracle import OracleProposer
from gates import make_gates
from harness.safeio import append_csv_safe, read_csv_safe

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
    rows, cache = [], {}
    for p in ps:
        proposer = OracleProposer(p, cfg["seed"])
        repair = proposer.propose(inst)
        key = json.dumps({"t": repair.template, "p": repair.params}, sort_keys=True, default=str)
        if key not in cache:                                   # gates are deterministic: decide once per unique repair
            cache[key] = evaluate_repair(inst, repair, gates)
        for r in cache[key]:
            rows.append({**r, "split": split, "seed": seed, "det_class": inst.det_class, "proposer": proposer.name,
                         "variant": str(inst.params.get("variant") or inst.params.get("col_a") or "")})
    return rows


def safe_task(args):
    """A failing task must not destroy a long run: return the error instead of raising."""
    try:
        return run_task(args), None
    except Exception as e:
        return [], f"{args[0]} seed={args[1]}: {type(e).__name__}: {e}"


def run_grid(scenarios, n_per_scenario, split="dev", gate_names=None, ps=None, workers=1, cfg=None, progress=True,
             out_path=None, resume=False, seed_start=None) -> pd.DataFrame:
    cfg = cfg or load_config()
    start = seed_start if seed_start is not None else (cfg["grid"]["dev_seed_start"] if split == "dev" else cfg["grid"]["test_seed_start"])
    ps = ps or cfg["grid"]["proposer_ps"]
    tasks = [(s, start + i, split, cfg, gate_names, ps) for s in scenarios for i in range(n_per_scenario)]
    out = Path(out_path) if out_path else None
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists() and resume:
            prior = read_csv_safe(out)
            done = set(zip(prior.scenario, prior.seed))
            skipped = len(tasks)
            tasks = [t for t in tasks if (t[0], t[1]) not in done]
            print(f"  resume: {skipped - len(tasks)} instances already done, {len(tasks)} left", flush=True)
        elif out.exists():
            out.unlink()
    rows, buf, failures, t0 = [], [], [], time.time()

    def flush():
        if out is not None and buf:
            if append_csv_safe(pd.DataFrame(buf), out):          # on a persistent lock the buffer is kept and retried at the next flush
                buf.clear()

    def collect(k, res):
        r, err = res
        rows.extend(r); buf.extend(r)
        if err:
            failures.append(err); print(f"  !! task failed: {err}", flush=True)
        if k % 10 == 0:
            flush()
            if progress:
                print(f"  {k}/{len(tasks)} instances ({time.time() - t0:.0f}s)", flush=True)

    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            for k, res in enumerate(ex.map(safe_task, tasks), 1):
                collect(k, res)
    else:
        for k, t in enumerate(tasks, 1):
            collect(k, safe_task(t))
    flush()
    if not rows and tasks:
        raise RuntimeError("every task failed; first error: " + (failures[0] if failures else "unknown"))
    df = read_csv_safe(out) if out is not None and out.exists() else pd.DataFrame(rows)
    df.attrs["failures"] = failures
    return df
