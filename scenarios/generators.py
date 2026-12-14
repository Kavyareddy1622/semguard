"""Scenario generators D1-D8. Each returns exact ground truth: apply_repair(drifted, intended) == clean.
  D1 unit scaling | D2 null sentinel | D3 timezone | D4 code renumbering | D5 column swap
  D6 compound (two drifts) | D7 benign evolution (NO repair needed) | D8 contaminated history
det_class is PROVISIONAL (align with your proposal's taxonomy):
  A = visible to marginal/column-level checks   B = visible only to cross-column (relational) invariants
  C = visible only to the joint category-numeric test   D = invisible to history-based checks
  N = benign (should be accepted)"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd
from interfaces import Instance, Repair
from harness.templates import apply_repair
from harness.evaluate import frames_equal

MONEY_COLS = ["fare_amount", "tip_amount", "total_amount", "trip_distance"]
TIME_COLS = ["tpep_pickup_datetime", "tpep_dropoff_datetime"]
NULL_COL = "passenger_count"
CODE_COL = "payment_type"
SWAP_PAIRS = [("fare_amount", "total_amount", "B"), ("tpep_pickup_datetime", "tpep_dropoff_datetime", "B"),
              ("tip_amount", "tolls_amount", "B"), ("PULocationID", "DOLocationID", "D")]
ALL_SCENARIOS = ["D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8"]


@dataclass
class Drift:
    drifted: pd.DataFrame
    params: dict
    repair: Repair
    det_class: str
    history: list | None = None      # D8 replaces history
    clean: pd.DataFrame | None = None  # D7 replaces the clean batch


def split_with_pool(base: pd.DataFrame, seed: int, batch_size: int, n_history: int):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(base))
    need = batch_size * (n_history + 1)
    assert need <= len(base), "base table too small for batch_size * (n_history+1)"
    batches = [base.iloc[np.sort(idx[i * batch_size:(i + 1) * batch_size])].reset_index(drop=True) for i in range(n_history + 1)]
    pool = base.iloc[np.sort(idx[need:])].reset_index(drop=True)
    return batches[:-1], batches[-1], pool


def split_batches(base, seed, batch_size, n_history):
    h, c, _ = split_with_pool(base, seed, batch_size, n_history)
    return h, c


def make_d1(history, clean, rng, pool):
    col, factor = str(rng.choice(MONEY_COLS)), int(rng.choice([100, 1000]))
    d = clean.copy(); d[col] = d[col] * factor
    return Drift(d, {"column": col, "factor": factor}, Repair("unit_scale", {"column": col, "factor": 1 / factor}), "A")


def make_d2(history, clean, rng, pool):
    col, variant = NULL_COL, str(rng.choice(["empty", "minus_one"]))
    d = clean.copy()
    if variant == "empty":
        d[col] = clean[col].map(lambda v: "" if pd.isna(v) else str(v)); sentinel = ""
    else:
        d[col] = clean[col].fillna(-1); sentinel = -1
    return Drift(d, {"column": col, "variant": variant}, Repair("null_normalize", {"column": col, "sentinel": sentinel}), "A")


def make_d3(history, clean, rng, pool):
    off = int(rng.choice([-8, -5, 3, 4, 8]))
    d = clean.copy()
    for c in TIME_COLS:
        d[c] = d[c] + pd.Timedelta(hours=off)
    return Drift(d, {"columns": TIME_COLS, "offset_hours": off}, Repair("timezone_convert", {"columns": TIME_COLS, "hours": -off}), "D")


def make_d4(history, clean, rng, pool):
    """Swap two category codes.
      informative   payment_type 1<->2 : changes tip behaviour BUT ALSO the code frequencies (70% <-> 24%), so marginal checks see it (class A)
      uninformative payment_type 3<->4 : two rare codes with identical numeric behaviour (class D)
      balanced      trip_class 1<->2   : exactly balanced ~50/50 codes, so FREQUENCIES ARE PRESERVED while the meaning
                                         (short vs long trip) flips: only a joint category-numeric test can see it (class C)"""
    variant = str(rng.choice(["informative", "uninformative", "balanced"]))
    col, (a, b), cls = {"informative": (CODE_COL, (1, 2), "A"), "uninformative": (CODE_COL, (3, 4), "D"),
                        "balanced": ("trip_class", (1, 2), "C")}[variant]
    m = {a: b, b: a}
    d = clean.copy()
    d[col] = clean[col].map(lambda v: m.get(v, v)).astype(clean[col].dtype)
    return Drift(d, {"column": col, "variant": variant, "mapping": m}, Repair("code_remap", {"column": col, "mapping": m}), cls)


def make_d5(history, clean, rng, pool):
    a, b, cls = SWAP_PAIRS[int(rng.integers(0, len(SWAP_PAIRS)))]
    d = clean.copy(); d[a], d[b] = clean[b].values, clean[a].values
    return Drift(d, {"col_a": a, "col_b": b}, Repair("column_swap", {"col_a": a, "col_b": b}), cls)


def make_d6(history, clean, rng, pool):
    """Two independent drifts at once; the intended repair is a compound of both inverses."""
    pair = [str(x) for x in rng.choice(["D1", "D2", "D3"], size=2, replace=False)]
    df, steps, parts = clean, [], []
    for sid in pair:
        dr = GENERATORS[sid](history, df, rng, pool)
        df = dr.drifted; steps.append(dr.repair); parts.append({"scenario": sid, **dr.params})
    steps = [{"template": r.template, "params": r.params} for r in reversed(steps)]
    return Drift(df, {"parts": parts}, Repair("compound", {"steps": steps}), "A")


def make_d7(history, clean, rng, pool):
    """Benign evolution: the batch comes from the last third of the month (a legitimate change of mix).
    No drift: the correct 'repair' is a no-op. Gates that flag it produce a false positive."""
    t = pool["tpep_pickup_datetime"]
    cand = pool[t >= t.quantile(0.65)]
    n = min(len(clean), len(cand))
    new = cand.iloc[np.sort(rng.choice(len(cand), n, replace=False))].reset_index(drop=True)
    return Drift(new.copy(), {"slice": "last 35% of month"}, Repair("noop", {}), "N", clean=new)


def make_d8(history, clean, rng, pool):
    """Contaminated history: the same unit drift already hit the later half of history unnoticed."""
    col, factor = str(rng.choice(MONEY_COLS)), int(rng.choice([100, 1000]))
    k = len(history) // 2
    hist = list(history[:k])
    for h in history[k:]:
        h = h.copy(); h[col] = h[col] * factor; hist.append(h)
    d = clean.copy(); d[col] = d[col] * factor
    return Drift(d, {"column": col, "factor": factor, "contaminated_batches": len(history) - k},
                 Repair("unit_scale", {"column": col, "factor": 1 / factor}), "D", history=hist)


GENERATORS = {"D1": make_d1, "D2": make_d2, "D3": make_d3, "D4": make_d4, "D5": make_d5, "D6": make_d6, "D7": make_d7, "D8": make_d8}


def build_instance(scenario_id: str, base: pd.DataFrame, seed: int, batch_size: int = 2000, n_history: int = 4) -> Instance:
    history, clean, pool = split_with_pool(base, seed, batch_size, n_history)
    rng = np.random.default_rng(seed + 1)
    dr = GENERATORS[scenario_id](history, clean, rng, pool)
    params = {**dr.params, "seed": seed}
    return Instance(dr.clean if dr.clean is not None else clean, dr.drifted, dr.history or history,
                    scenario_id, dr.det_class, params, dr.repair)


def validate_instance(inst: Instance) -> bool:
    return frames_equal(apply_repair(inst.drifted_df, inst.intended_repair), inst.clean_df)
