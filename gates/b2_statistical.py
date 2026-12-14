"""B2: per-column marginal checks of the REPAIRED batch against pooled history.
Continuous columns (> max_discrete distinct values): KS test (with effect-size floor) + PSI on history-quantile bins.
Low-cardinality columns (<= max_discrete values, e.g. near-constant surcharges, codes): PSI over the category proportions
(quantile bins collapse on near-constant columns and would flag ordinary batches)."""
import numpy as np
from scipy.stats import ks_2samp
from interfaces import Gate, Decision
from harness.config import load_config
from harness.templates import apply_repair
from gates.utils import numeric_view, pooled, psi


def category_psi(h: np.ndarray, a: np.ndarray) -> float:
    levels = np.union1d(np.unique(h), np.unique(a))
    p = np.array([(h == v).mean() for v in levels]).clip(1e-4, None)
    q = np.array([(a == v).mean() for v in levels]).clip(1e-4, None)
    return float(np.sum((q - p) * np.log(q / p)))


class B2Statistical(Gate):
    name = "B2"

    def __init__(self, cfg=None):
        self.c = (cfg or load_config())["b2"]
        self.kinds = "fi" if self.c.get("skip_datetime", True) else "fiM"          # absolute timestamps are expected to move; skip them by default

    def decide(self, repair, drifted_df, history):
        try:
            out = apply_repair(drifted_df, repair)
        except Exception as e:
            return Decision("reject", f"repair failed: {e}")
        H = pooled(history)
        worst, escalate = None, None
        for col in H.columns:
            if H[col].dtype.kind not in self.kinds or col not in out:
                continue
            h, a = numeric_view(H[col]).dropna().to_numpy(), numeric_view(out[col])
            if a.isna().mean() > 0.5:
                return Decision("reject", f"{col} no longer numeric", {"column": col})
            a = a.dropna().to_numpy()
            if len(h) == 0 or len(a) == 0:
                continue
            if len(np.unique(h)) <= self.c.get("max_discrete", 30):          # low-cardinality: category proportions
                p = category_psi(h, a)
                info = {"column": col, "psi": round(p, 3), "test": "category_psi"}
                if p >= self.c["psi_reject"]:
                    if worst is None or p > worst["psi"]:
                        worst = info
                elif p >= self.c["psi_escalate"] and escalate is None:
                    escalate = info
                continue
            ks = ks_2samp(h, a)
            p = psi(h, a, self.c["n_bins"])
            info = {"column": col, "ks_stat": round(float(ks.statistic), 3), "ks_p": float(ks.pvalue), "psi": round(p, 3)}
            if (ks.statistic > self.c["ks_stat_threshold"] and ks.pvalue < self.c["ks_alpha"]) or p >= self.c["psi_reject"]:
                if worst is None or p > worst["psi"]:
                    worst = info
            elif p >= self.c["psi_escalate"] and escalate is None:
                escalate = info
        if worst:
            return Decision("reject", f"marginal shift in {worst['column']} (PSI={worst['psi']})", worst)
        if escalate:
            return Decision("escalate", f"moderate PSI in {escalate['column']}", escalate)
        return Decision("accept", "marginals consistent with history")
