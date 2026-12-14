"""B4: automatic per-column profile with Great-Expectations-style expectations (custom profiler, no GE dependency;
state this in the paper). Expectations: dtype, null rate, min/max (mostly).
Continuous columns (> max_discrete distinct values): mean within 4 standard errors, std within a factor of the historical std.
Low-cardinality columns: each category's proportion within 4 binomial standard errors (+ a small floor) -
mean/std tests are meaningless on near-constant columns and would reject ordinary batches."""
import numpy as np
from interfaces import Gate, Decision
from harness.config import load_config
from harness.templates import apply_repair
from gates.utils import numeric_view, pooled


class B4Profile(Gate):
    name = "B4"

    def __init__(self, cfg=None):
        self.c = (cfg or load_config())["b4"]
        self.kinds = "fi" if self.c.get("skip_datetime", True) else "fiM"

    def decide(self, repair, drifted_df, history):
        try:
            out = apply_repair(drifted_df, repair)
        except Exception as e:
            return Decision("reject", f"repair failed: {e}")
        H, c = pooled(history), self.c
        for col in H.columns:
            if col not in out or out[col].dtype.kind != H[col].dtype.kind:
                return Decision("reject", f"expect_column_type: {col}", {"column": col})
            nr_h = float(numeric_view(H[col]).isna().mean()); nr = float(numeric_view(out[col]).isna().mean())
            if nr > nr_h + c["null_slack"] + 0.5 * nr_h:
                return Decision("reject", f"expect_null_rate: {col} ({nr:.1%} vs {nr_h:.1%})", {"column": col})
            if H[col].dtype.kind not in self.kinds:
                continue
            h, a = numeric_view(H[col]).dropna().to_numpy(), numeric_view(out[col]).dropna().to_numpy()
            if len(h) < 30 or len(a) < 30:
                continue
            if ((a < h.min()) | (a > h.max())).mean() > 0.01:
                return Decision("reject", f"expect_values_between: {col} (mostly=0.99)", {"column": col})
            if len(np.unique(h)) <= c.get("max_discrete", 30):                # low-cardinality: category proportions
                for v in np.unique(h):
                    p = float((h == v).mean())
                    if p < 0.001:
                        continue
                    ph = float((a == v).mean())
                    if abs(ph - p) > c.get("cat_z", 4.0) * np.sqrt(p * (1 - p) / len(a)) + c.get("cat_floor", 0.01):
                        return Decision("reject", f"expect_category_proportion: {col}={v:g} ({ph:.1%} vs {p:.1%})", {"column": col})
                continue
            sem = h.std() / np.sqrt(len(a))
            if abs(a.mean() - h.mean()) > c["mean_z"] * sem + 1e-9 * abs(h.mean()):
                return Decision("reject", f"expect_mean_between: {col} ({a.mean():.4g} vs {h.mean():.4g})", {"column": col})
            if h.std() > 0 and not (h.std() / c["std_factor"] <= a.std() <= h.std() * c["std_factor"]):
                return Decision("reject", f"expect_std_between: {col}", {"column": col})
        return Decision("accept", "profile expectations met")
