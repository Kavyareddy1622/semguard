"""Compact, ground-truth-free description of what the drift trigger sees. This is the ONLY information the LLM gets
(plus the template list): column type changes, marginal shifts, violated invariants, joint-test findings."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from invariants.cache import get_models
from invariants.miner import violations
from invariants.utils import numeric_view, pooled


def describe_drift(inst, cfg=None, max_items: int = 8) -> str:
    H, D, lines = pooled(inst.history), inst.drifted_df, []
    for c in H.columns:                                                   # type changes
        if D[c].dtype.kind != H[c].dtype.kind:
            lines.append(f"- column '{c}' changed type from {H[c].dtype} to {D[c].dtype}; first values: {D[c].head(4).tolist()}")
    for c in H.columns:                                                   # marginal shifts of numeric columns
        if H[c].dtype.kind in "fi" and D[c].dtype.kind in "fi":
            h, d = H[c].dropna().to_numpy(float), D[c].dropna().to_numpy(float)
            if len(h) and len(d) and ks_2samp(h, d).statistic > 0.2:
                mh, md = np.median(h), np.median(d)
                ratio = f"median is {md / mh:.3g}x the historical median" if mh else "distribution shifted"
                lines.append(f"- column '{c}': {ratio} (KS={ks_2samp(h, d).statistic:.2f})")
        elif H[c].dtype.kind == "M" and D[c].dtype.kind == "M":           # time-of-day profile
            ph = H[c].dt.hour.value_counts(normalize=True).reindex(range(24), fill_value=0).to_numpy()
            pd_ = D[c].dt.hour.value_counts(normalize=True).reindex(range(24), fill_value=0).to_numpy()
            tv = lambda s: 0.5 * np.abs(np.roll(pd_, -s) - ph).sum()
            best = min(range(24), key=tv)
            if best != 0 and tv(0) > 0.1 and tv(best) < 0.7 * tv(0):
                lines.append(f"- column '{c}': hour-of-day profile looks shifted by about {best if best <= 12 else best - 24:+d} hours relative to history")
    for c in H.columns:                                                   # a few repeated values that never occur in clean history
        if H[c].dtype.kind in "fi" and D[c].dtype.kind in "fi":
            d, lo, hi = D[c].dropna(), H[c].min(), H[c].max()
            odd = d[(d < lo) | (d > hi)]
            if len(d) and 0.005 < len(odd) / len(d) and odd.nunique() <= 3:
                v = odd.value_counts().index[0]
                lines.append(f"- column '{c}': the value {v:g} appears in {len(odd) / len(d):.1%} of rows but never occurs in clean history (possible placeholder value)")
    invs, joint = get_models(inst.history, cfg)
    for inv, res in sorted(violations(invs, D), key=lambda t: -t[1].rate)[:max_items]:
        lines.append(f"- violated rule from clean history: {res.message}")
    for f in joint.check(D)[:3]:
        lines.append(f"- {f.message}" + (f"; suggested mapping batch->history {f.mapping}" if f.mapping else ""))
    return "\n".join(lines[:max_items + 4]) if lines else "- no marginal or relational anomaly detected"
