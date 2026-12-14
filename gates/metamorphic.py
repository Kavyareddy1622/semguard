"""Gold-free metamorphic checks on a repair: no ground truth needed."""
import numpy as np
import pandas as pd
from interfaces import Repair
from harness.templates import apply_repair, inverse_repair, touched_columns
from harness.evaluate import frames_equal


def run_metamorphic(repair: Repair, df: pd.DataFrame, seed: int = 0) -> list[dict]:
    """Return a list of failed relations (empty list = all hold)."""
    fails = []
    try:
        out = apply_repair(df, repair)
    except Exception as e:
        return [{"relation": "executes", "message": f"repair raised {type(e).__name__}: {e}"}]
    if len(out) != len(df) or not out.index.equals(df.index):
        fails.append({"relation": "row_count_and_keys", "message": f"row count/index changed ({len(df)} -> {len(out)})"})
    touched = touched_columns(repair)
    if "compound" != repair.template:
        pass
    for c in df.columns:                                    # locality: untouched columns must be unchanged
        if c not in touched and c in out and not df[c].reset_index(drop=True).equals(out[c].reset_index(drop=True)):
            fails.append({"relation": "locality", "message": f"column {c} changed but the repair does not target it"})
            break
    perm = np.random.default_rng(seed).permutation(len(df))   # order invariance
    try:
        out2 = apply_repair(df.iloc[perm], repair)
        if not frames_equal(out.iloc[perm], out2):
            fails.append({"relation": "order_invariance", "message": "shuffling rows changed the repaired values"})
    except Exception as e:
        fails.append({"relation": "order_invariance", "message": f"failed on shuffled input: {e}"})
    if repair.template in ("null_normalize", "noop"):         # idempotence where applicable
        try:
            if not frames_equal(apply_repair(out, repair), out):
                fails.append({"relation": "idempotence", "message": "applying the repair twice changed the data"})
        except Exception as e:
            fails.append({"relation": "idempotence", "message": f"second application failed: {e}"})
    inv = inverse_repair(repair)                              # inverse consistency for reversible repairs
    if inv is not None:
        try:
            if not frames_equal(apply_repair(out, inv), df):
                fails.append({"relation": "inverse_consistency", "message": "inverse repair does not restore the input"})
        except Exception as e:
            fails.append({"relation": "inverse_consistency", "message": f"inverse failed: {e}"})
    return fails
