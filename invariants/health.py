"""History-health check (teammate's Week 3 idea, made configurable and tested).
If the clean-history batches disagree on the SCALE of a numeric column, the history is probably contaminated (an earlier silent drift
was already absorbed into it) and mined rules cannot be trusted: SemGuard then escalates instead of verifying.
Scale of a column in a batch = absolute 90th percentile; inconsistency = max/min over batches > max_ratio.
Zero-dominated columns (a batch with q90 == 0, e.g. rare fees) have no defined ratio and are ignored; treating them as infinite
ratios would falsely escalate ~2% of clean taxi histories (airport_fee)."""
from __future__ import annotations
import numpy as np
import pandas as pd


_CACHE: dict = {}


def history_scale_report(history: list) -> dict:
    """{column: max/min ratio of the per-batch abs q90} for numeric columns with a defined ratio. Cached per history (it is asked once per decision)."""
    key = tuple(id(h) for h in history)
    if key in _CACHE:
        return _CACHE[key][1]
    out = _scale_report(history)
    if len(_CACHE) >= 64:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[key] = (history, out)                                     # keep `history` alive so the ids stay valid
    return out


def _scale_report(history: list) -> dict:
    out = {}
    for c in history[0].columns:
        if history[0][c].dtype.kind not in "fi":
            continue
        q = np.array([np.abs(pd.to_numeric(h[c], errors="coerce").dropna()).quantile(0.9) for h in history], dtype=float)
        if not np.all(np.isfinite(q)) or q.max() == 0 or q.min() == 0:
            continue
        out[c] = float(q.max() / q.min())
    return out


def history_inconsistent(history: list, max_ratio: float = 10.0):
    """(is_inconsistent, worst_column, worst_ratio)"""
    rep = history_scale_report(history)
    if not rep:
        return False, None, 1.0
    col = max(rep, key=rep.get)
    return rep[col] > max_ratio, col, rep[col]
