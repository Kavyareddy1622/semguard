"""B3 (AVH-style): per-column constraints learned from history; the repaired batch must overlap them.
Numeric: value range. Low-cardinality: value domain. All: dtype and null rate. (Implemented from the published idea.)"""
from interfaces import Gate, Decision
from harness.config import load_config
from harness.templates import apply_repair
from gates.utils import numeric_view, pooled


class B3HistoryOverlap(Gate):
    name = "B3"

    def __init__(self, cfg=None):
        self.c = (cfg or load_config())["b3"]

    def decide(self, repair, drifted_df, history):
        try:
            out = apply_repair(drifted_df, repair)
        except Exception as e:
            return Decision("reject", f"repair failed: {e}")
        H, c = pooled(history), self.c
        for col in H.columns:
            if col not in out:
                return Decision("reject", f"column {col} missing", {"column": col})
            if out[col].dtype.kind != H[col].dtype.kind:
                return Decision("reject", f"dtype of {col} differs from history", {"column": col})
            nr_h = max(float(numeric_view(h[col]).isna().mean()) for h in history)
            nr = float(numeric_view(out[col]).isna().mean())
            if nr > nr_h * 1.5 + 0.02:
                return Decision("reject", f"null rate of {col} outside history ({nr:.1%})", {"column": col})
            if H[col].dtype.kind in "fiM":
                v, a = numeric_view(H[col]).dropna(), numeric_view(out[col]).dropna()
                if len(v) == 0 or len(a) == 0:
                    continue
                span = max(v.max() - v.min(), 1e-9)
                lo, hi = v.min() - c["range_slack"] * span, v.max() + c["range_slack"] * span
                frac = float(((a < lo) | (a > hi)).mean())
                if frac > c["max_outside"]:
                    return Decision("reject", f"{frac:.1%} of {col} outside historical range", {"column": col, "outside": round(frac, 3)})
            if H[col].dtype.kind in "iuOf" and H[col].nunique() <= c["max_domain"]:
                unseen = float((~out[col].dropna().isin(set(H[col].dropna()))).mean()) if out[col].notna().any() else 0.0
                if unseen > c["max_unseen"]:
                    return Decision("reject", f"{unseen:.1%} of {col} values never seen in history", {"column": col, "unseen": round(unseen, 3)})
        return Decision("accept", "within historical ranges and domains")
