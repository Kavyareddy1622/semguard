"""Joint category-numeric test (SemGuard's gate for frequency-preserving recodings).
For each (categorical column, numeric column) pair whose association is strong in clean history (eta^2 >= tau):
  1. level-shift test : per level, KS test of batch vs history, Holm-corrected, plus an effect-size floor
                        (Wasserstein distance / std of the numeric column) so huge samples do not flag trivial shifts
  2. level-permutation: compare the batch to history under the identity labelling and under the best one-to-one
                        relabelling (minimum-cost assignment). A clear gain means the codes were permuted."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import ks_2samp, wasserstein_distance
from statsmodels.stats.multitest import multipletests
from invariants.utils import numeric_view, pooled
from harness.config import load_config


@dataclass
class JointFinding:
    kind: str                 # "level_shift" | "relabel"
    cat: str
    num: str
    level: object
    effect: float
    p_adj: float | None
    mapping: dict | None      # relabel: batch level -> history level it resembles
    message: str

    def as_counterexample(self) -> dict:
        return {"joint": True, "kind": self.kind, "category": self.cat, "numeric": self.num, "level": self.level,
                "effect_size": round(self.effect, 3), "p_adj": self.p_adj, "suggested_mapping": self.mapping, "message": self.message}


def _is_categorical(s: pd.Series, max_levels: int) -> bool:
    if s.dtype.kind in "iub":
        return 2 <= s.nunique() <= max_levels
    if s.dtype.kind == "f":
        v = s.dropna()
        return 2 <= v.nunique() <= max_levels and bool(np.all(np.mod(v, 1) == 0))
    return False


class JointTest:
    def __init__(self, cfg: dict | None = None):
        self.c = (cfg or load_config())["joint"]
        self.pairs: list = []
        self.hist: dict = {}      # (cat, num) -> {level: ndarray}
        self.scale: dict = {}
        self.eta: dict = {}

    @classmethod
    def fit(cls, history: list, cfg: dict | None = None, stability: bool = True) -> "JointTest":
        """Fit on all history. With `stability`, drop any pair whose relation fitted on the earlier half of history
        already fails on the later half (a past silent drift or a regime change would otherwise poison the baseline)."""
        jt = cls._fit_raw(history, cfg)
        if stability and len(history) >= 2:
            frac = (cfg or load_config())["miner"].get("stability_train_frac", 0.5)
            k = max(1, min(len(history) - 1, int(round(frac * len(history)))))
            early = cls._fit_raw(history[:k], cfg)
            unstable = {(f.cat, f.num) for b in history[k:] for f in early.check(b)}
            jt.pairs = [p for p in jt.pairs if p not in unstable and p in early.pairs]
        return jt

    @classmethod
    def _fit_raw(cls, history: list, cfg: dict | None = None) -> "JointTest":
        jt = cls(cfg); H = pooled(history); c = jt.c
        cats = [col for col in H.columns if _is_categorical(H[col], c["max_levels"])]
        nums = [col for col in H.columns if H[col].dtype.kind == "f" and H[col].nunique() >= 20]
        for cat in cats:
            for num in nums:
                if cat == num:
                    continue
                y = numeric_view(H[num]); m = y.notna() & H[cat].notna()
                if m.sum() < 200 or y[m].std() == 0:
                    continue
                g = y[m].groupby(H[cat][m])
                grand = y[m].mean()
                ssb = float(sum(len(v) * (v.mean() - grand) ** 2 for _, v in g))
                eta = ssb / float(((y[m] - grand) ** 2).sum())
                if eta < c["tau"]:
                    continue
                levels = {lv: v.to_numpy() for lv, v in g if len(v) >= c["min_level_n"]}
                if len(levels) < 2:
                    continue
                jt.pairs.append((cat, num)); jt.hist[(cat, num)] = levels
                jt.scale[num] = float(y[m].std()); jt.eta[(cat, num)] = eta
        return jt

    def describe(self) -> list[str]:
        return [f"joint: {cat} x {num} (eta^2 = {self.eta[(cat, num)]:.2f}, levels = {sorted(self.hist[(cat, num)])})" for cat, num in self.pairs]

    def check(self, df: pd.DataFrame) -> list[JointFinding]:
        c, out, tests = self.c, [], []
        for cat, num in self.pairs:
            if cat not in df or num not in df:
                continue
            y = numeric_view(df[num]); m = y.notna() & df[cat].notna()
            if m.sum() < c["min_level_n"]:
                continue
            batch = {lv: v.to_numpy() for lv, v in y[m].groupby(df[cat][m]) if len(v) >= c["min_level_n"]}
            hist, std = self.hist[(cat, num)], self.scale[num]
            common = [lv for lv in batch if lv in hist]
            for lv in common:
                tests.append((cat, num, lv, float(ks_2samp(batch[lv], hist[lv]).pvalue),
                              float(wasserstein_distance(batch[lv], hist[lv]) / std)))
            if len(common) >= 2:                                  # level-permutation statistic
                C = np.array([[wasserstein_distance(batch[i], hist[j]) / std for j in common] for i in common])
                r, col = linear_sum_assignment(C)
                if any(r != col):
                    gain = (float(np.trace(C)) - float(C[r, col].sum())) / len(common)
                    if gain >= c["perm_delta"]:
                        mp = {common[i]: common[j] for i, j in zip(r, col) if i != j}
                        out.append(JointFinding("relabel", cat, num, list(mp), gain, None, mp,
                                   f"codes of {cat} look relabelled: in {num}, batch level {_fmt(mp)} behaves like the history level it maps to"))
        if tests:
            padj = multipletests([t[3] for t in tests], alpha=c["alpha"], method="holm")[1]
            for (cat, num, lv, p, eff), pa in zip(tests, padj):
                if pa < c["alpha"] and eff >= c["delta"]:
                    out.append(JointFinding("level_shift", cat, num, lv, eff, float(pa), None,
                               f"{num} given {cat}={lv} differs from history (effect size {eff:.2f}, Holm p={pa:.1e})"))
        return out


def _fmt(mp: dict) -> str:
    return ", ".join(f"{k}->{v}" for k, v in mp.items())
