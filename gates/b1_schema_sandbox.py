"""B1 (DriftMender-style): schema diff + sandbox execution + small-sample row check with LOOSE ranges."""
import numpy as np
from interfaces import Gate, Decision
from harness.config import load_config
from harness.sandbox import run_in_sandbox, SandboxError
from gates.utils import numeric_view, pooled


class B1SchemaSandboxSample(Gate):
    name = "B1"

    def __init__(self, cfg=None):
        self.c = (cfg or load_config())["b1"]

    def decide(self, repair, drifted_df, history):
        try:
            out = run_in_sandbox(drifted_df, repair, self.c["sandbox_timeout"])
        except SandboxError as e:
            return Decision("reject", f"sandbox failure: {e}")
        ref = history[-1]
        if list(out.columns) != list(ref.columns):
            return Decision("reject", "schema diff: columns differ")
        bad = [c for c in ref.columns if out[c].dtype.kind != ref[c].dtype.kind]
        if bad:
            return Decision("reject", f"schema diff: dtype changed for {bad[0]}", {"column": bad[0]})
        H = pooled(history)
        sample = out.sample(min(self.c["sample_rows"], len(out)), random_state=0)
        for col in ref.columns:
            if ref[col].dtype.kind not in "fiM":
                continue
            h, s = numeric_view(H[col]), numeric_view(sample[col])
            hp = float(h.isna().mean())                         # tolerance = max(fixed margin, 4 binomial standard errors of a 100-row sample)
            tol = max(self.c["max_null_increase"], 4 * np.sqrt(hp * (1 - hp) / max(len(s), 1)))
            if s.isna().mean() > hp + tol:
                return Decision("reject", f"sample check: null rate up in {col}", {"column": col})
            hv = h.dropna()
            if len(hv) == 0 or s.dropna().empty:
                continue
            span = max(hv.max() - hv.min(), 1e-9)
            lo, hi = hv.min() - self.c["range_slack"] * span, hv.max() + self.c["range_slack"] * span
            if ((s.dropna() < lo) | (s.dropna() > hi)).any():
                return Decision("reject", f"sample check: {col} far outside historical range", {"column": col})
        return Decision("accept", "schema, sandbox and sample checks passed")
