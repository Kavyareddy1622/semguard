"""Invariant miner v1: dtype, range, null/sentinel profile, ordering, arithmetic identities, + simple stability check."""
from __future__ import annotations
from dataclasses import dataclass
from itertools import combinations, permutations
import numpy as np
import pandas as pd
from scipy.optimize import nnls, least_squares
from scipy.stats import spearmanr
from invariants.utils import numeric_view, pooled
from harness.config import load_config


@dataclass
class InvResult:
    violated: bool
    rate: float
    message: str


class Invariant:
    family = "base"
    name = ""
    max_rate = 0.005

    def check(self, df: pd.DataFrame) -> InvResult: ...
    def describe(self) -> str: return self.name
    def cols(self) -> tuple: return ()
    def key(self) -> tuple: return (self.family, tuple(self.cols()))
    def mask(self, df: pd.DataFrame):
        """Boolean array of rows that violate the invariant (None if not row-level)."""
        return None


@dataclass
class DtypeInv(Invariant):
    column: str; kind: str
    family = "dtype"
    def __post_init__(self): self.name = f"dtype[{self.column}]={self.kind}"
    def cols(self): return (self.column,)
    def check(self, df):
        ok = df[self.column].dtype.kind == self.kind
        return InvResult(not ok, 0.0 if ok else 1.0, f"{self.column} dtype kind is {df[self.column].dtype.kind}, expected {self.kind}")


@dataclass
class RangeInv(Invariant):
    column: str; lo: float; hi: float; max_rate: float = 0.005
    family = "range"
    def __post_init__(self): self.name = f"range[{self.column}] in [{self.lo:.4g}, {self.hi:.4g}]"
    def cols(self): return (self.column,)
    def mask(self, df):
        v = numeric_view(df[self.column]); return ((v < self.lo) | (v > self.hi)).to_numpy()
    def check(self, df):
        v = numeric_view(df[self.column]).dropna()
        rate = float(((v < self.lo) | (v > self.hi)).mean()) if len(v) else 0.0
        above = float((v > self.hi).mean()) if len(v) else 0.0
        direction = "above" if above >= rate / 2 else "below"
        return InvResult(rate > self.max_rate, rate, f"{rate:.1%} of {self.column} values are {direction} the historical range [{self.lo:.4g}, {self.hi:.4g}]")


@dataclass
class NullProfileInv(Invariant):
    column: str; max_null: float; empty_string_ok: bool
    family = "null_profile"
    def __post_init__(self): self.name = f"nulls[{self.column}] <= {self.max_null:.3f}, empty_string_ok={self.empty_string_ok}"
    def cols(self): return (self.column,)
    def check(self, df):
        s = df[self.column]
        nr = float(numeric_view(s).isna().mean())
        empties = int((s == "").sum()) if s.dtype.kind == "O" else 0
        bad = nr > self.max_null or (empties > 0 and not self.empty_string_ok)
        return InvResult(bad, nr, f"{self.column}: null rate {nr:.1%}, {empties} empty strings")


@dataclass
class OrderingInv(Invariant):
    a: str; b: str; max_rate: float = 0.001
    family = "ordering"
    def __post_init__(self): self.name = f"order: {self.a} <= {self.b}"
    def cols(self): return (self.a, self.b)
    def mask(self, df):
        x, y = numeric_view(df[self.a]), numeric_view(df[self.b]); return ((x > y) & x.notna() & y.notna()).to_numpy()
    def check(self, df):
        x, y = numeric_view(df[self.a]), numeric_view(df[self.b])
        m = x.notna() & y.notna()
        rate = float((x[m] > y[m]).mean()) if m.any() else 0.0
        return InvResult(rate > self.max_rate, rate, f"{rate:.1%} of rows have {self.a} > {self.b}")


@dataclass
class ArithmeticInv(Invariant):
    target: str; components: tuple; tol: float; max_rate: float = 0.005
    family = "arithmetic"
    def __post_init__(self): self.name = f"arith: {self.target} = {' + '.join(self.components)} (tol {self.tol:.3g})"
    def cols(self): return (self.target, *self.components)
    def key(self): return (self.family, (self.target,))
    def mask(self, df):
        y = numeric_view(df[self.target]); sm = sum(numeric_view(df[c]).fillna(0) for c in self.components)
        return (((y - sm).abs() > self.tol) & y.notna()).to_numpy()
    def check(self, df):
        y = numeric_view(df[self.target])
        s = sum(numeric_view(df[c]).fillna(0) for c in self.components)
        m = y.notna()
        rate = float(((y[m] - s[m]).abs() > self.tol).mean()) if m.any() else 0.0
        return InvResult(rate > self.max_rate, rate, f"{rate:.1%} of rows violate {self.name}")



@dataclass
class ApproxFDInv(Invariant):
    """lhs determines rhs for most rows (approximate functional dependency learned from history)."""
    lhs: str; rhs: str; mapping: dict; conf: float; max_rate: float = 0.05
    family = "fd"
    def __post_init__(self): self.name = f"fd: {self.lhs} -> {self.rhs} (conf {self.conf:.3f})"
    def cols(self): return (self.lhs, self.rhs)
    def _bad(self, df):
        exp = df[self.lhs].map(self.mapping)
        valid = exp.notna() & df[self.rhs].notna()
        return valid, ((df[self.rhs] != exp) & valid)
    def mask(self, df): return self._bad(df)[1].to_numpy()
    def check(self, df):
        valid, bad = self._bad(df)
        rate = float(bad.sum() / valid.sum()) if valid.sum() >= 20 else 0.0
        return InvResult(rate > self.max_rate, rate, f"{rate:.1%} of rows break {self.lhs} -> {self.rhs} (history: {1 - self.conf:.1%})")


@dataclass
class RankCorrInv(Invariant):
    """Spearman rank correlation between two numeric columns stays near its historical value."""
    a: str; b: str; rho: float; tol: float
    family = "rankcorr"
    def __post_init__(self): self.name = f"rankcorr: spearman({self.a}, {self.b}) ~ {self.rho:.2f} +/- {self.tol:.2f}"
    def cols(self): return (self.a, self.b)
    def check(self, df):
        x, y = numeric_view(df[self.a]), numeric_view(df[self.b]); m = x.notna() & y.notna()
        if m.sum() < 50:
            return InvResult(False, 0.0, "too few rows")
        r = float(spearmanr(x[m], y[m]).statistic); diff = abs(r - self.rho)
        return InvResult(diff > self.tol, diff, f"spearman({self.a}, {self.b}) is {r:.2f}, history {self.rho:.2f}")


@dataclass
class ScaleInv(Invariant):
    """Robust location/scale of a continuous column (median and 90th percentile of a batch) stays inside the band
    seen across historical batches. Catches unit/scale errors that rank-based and ordering invariants cannot see."""
    column: str; bands: dict
    family = "scale"
    def __post_init__(self):
        self.name = f"scale[{self.column}]: " + ", ".join(f"q{int(q * 100)} in [{lo:.4g}, {hi:.4g}]" for q, (lo, hi) in self.bands.items())
    def cols(self): return (self.column,)
    def check(self, df):
        v = numeric_view(df[self.column]).dropna()
        if len(v) < 50:
            return InvResult(False, 0.0, "too few rows")
        worst, msg = 0.0, ""
        for q, (lo, hi) in self.bands.items():
            x, mid = float(v.quantile(q)), (lo + hi) / 2
            if x < lo or x > hi:
                dev = abs(x - mid) / max(abs(mid), 1e-9)
                if dev > worst:
                    worst, msg = dev, f"{self.column}: the {int(q * 100)}th percentile is {x:.4g}, but historical batches stay within [{lo:.4g}, {hi:.4g}]"
        return InvResult(worst > 0, worst, msg or "ok")


def _candidates(batches: list, cfg: dict) -> list[Invariant]:
    c = cfg["miner"]
    H = pooled(batches)
    invs: list[Invariant] = []
    meas = [col for col in H.columns if H[col].dtype.kind in "fiM"]
    for col in H.columns:
        invs.append(DtypeInv(col, H[col].dtype.kind))
    for col in meas:
        v = numeric_view(H[col]).dropna()
        if len(v):
            span = max(v.max() - v.min(), 1e-9)
            invs.append(RangeInv(col, float(v.min() - c["range_slack"] * span), float(v.max() + c["range_slack"] * span), c["max_violation_rate"]))
        nulls = [float(numeric_view(b[col]).isna().mean()) for b in batches]
        empty_ok = bool((H[col] == "").any()) if H[col].dtype.kind == "O" else False
        invs.append(NullProfileInv(col, max(nulls) * 1.5 + 0.01, empty_ok))
    rich = [col for col in meas if H[col].nunique() >= 10 and H[col].dtype.kind in "fM"]   # no integer ID/code columns
    for a, b in permutations(rich, 2):
        if (H[a].dtype.kind == "M") != (H[b].dtype.kind == "M"):     # never compare time with numbers
            continue
        x, y = numeric_view(H[a]), numeric_view(H[b])
        m = x.notna() & y.notna()
        if m.sum() < 50:
            continue
        support = float((x[m] <= y[m]).mean())
        strict = float((x[m] < y[m]).mean())
        if support >= c["ordering_min_support"] and strict >= c["ordering_min_strict"]:
            invs.append(OrderingInv(a, b, c["max_violation_rate"]))
    floats = [col for col in meas if H[col].dtype.kind == "f"]
    sample = H.sample(min(len(H), 6000), random_state=0)
    for t in floats:
        if H[t].nunique() < 20:                               # identities need a rich target; low-cardinality targets give coincidences
            continue                                          # (e.g. congestion 2.5 == 1 passenger + 0.5 + 1.0)
        others = [o for o in floats if o != t]
        y = numeric_view(sample[t])
        m = y.notna().to_numpy()
        if len(others) < 2 or m.sum() < 50:
            continue
        X = np.column_stack([numeric_view(sample[o]).fillna(0).to_numpy() for o in others])[m]
        yy = y.to_numpy()[m]
        # which columns are summed? Binary choice per column, chosen by L1 loss (robust to rows that break the identity).
        coef, _ = nnls(X, yy)
        sel = coef > 0.5
        l1 = lambda sv: float(np.abs(yy - X[:, sv].sum(axis=1)).mean()) if sv.any() else float(np.abs(yy).mean())
        best = l1(sel)
        for _ in range(20):                                   # local search: toggle one column at a time
            improved = False
            n_o = len(others)
            moves = [(j,) for j in range(n_o)] + [(j, k2) for j in range(n_o) for k2 in range(j + 1, n_o)]   # single AND pair toggles (a swap needs two)
            for mv in moves:
                trial = sel.copy()
                for j in mv:
                    trial[j] = ~trial[j]
                v = l1(trial)
                if v < best - 1e-9:
                    sel, best, improved = trial, v, True
            if not improved:
                break
        if sel.sum() < 2:
            continue
        comps = [o for o, f in zip(others, sel) if f]
        resid = np.abs(yy - X[:, sel].sum(axis=1))
        if (resid < 0.011).mean() < c["arithmetic_min_support"]:
            continue
        good = resid[resid < 1.0]                             # tolerance learned only from rows that follow the identity
        tol = max(1.5 * float(np.quantile(good, c["arithmetic_resid_q"])), 0.01)
        if tol > 0.05 * float(np.std(yy)):                    # an identity must be much tighter than the column's own spread
            continue
        frac_ok = float((resid <= tol).mean())
        invs.append(ArithmeticInv(t, tuple(comps), tol, (1 - frac_ok) * 1.5 + 0.01))   # allowed violation rate learned from history

    # ---- approximate functional dependencies (low-cardinality lhs/rhs)
    small = [col for col in H.columns if H[col].dtype.kind in "iuOf" and 2 <= H[col].nunique() <= 30]
    for l in small:
        for r_ in small:
            if l == r_:
                continue
            sub = H[[l, r_]].dropna()
            if len(sub) < 200:
                continue
            li, lu = pd.factorize(sub[l]); ri, ru = pd.factorize(sub[r_])      # fast contingency table (crosstab is slow)
            if len(ru) < 2:
                continue
            ct = np.bincount(li * len(ru) + ri, minlength=len(lu) * len(ru)).reshape(len(lu), len(ru))
            total = ct.sum()
            conf = float(ct.max(axis=1).sum() / total)
            base_rate = float(ct.sum(axis=0).max() / total)
            if conf >= c["fd_min_conf"] and conf - base_rate >= c["fd_min_gain"]:
                mapping = {lu[i]: ru[int(ct[i].argmax())] for i in range(len(lu)) if ct[i].sum() >= 10}
                invs.append(ApproxFDInv(l, r_, mapping, conf, (1 - conf) * 1.5 + 0.01))
    # ---- rank-correlation structure between rich numeric columns
    rich_f = [col for col in H.columns if H[col].dtype.kind == "f" and H[col].nunique() >= 20]
    for a, b in combinations(rich_f, 2):
        per = []                                    # estimated PER BATCH: pooling batches would mix regimes (contaminated history)
        for bt in batches:
            xb, yb = numeric_view(bt[a]), numeric_view(bt[b]); mb = xb.notna() & yb.notna()
            if mb.sum() >= 50:
                per.append(float(spearmanr(xb[mb], yb[mb]).statistic))
        if not per:
            continue
        rho = float(np.median(per))
        if abs(rho) < c["rank_min_abs"]:
            continue
        sd = float(np.std(per)) if len(per) > 1 else 0.0
        invs.append(RankCorrInv(a, b, rho, max(c["rank_min_tol"], 4 * sd)))
    # ---- robust location/scale of continuous columns (per-batch quantiles)
    for col in [x for x in H.columns if H[x].dtype.kind == "f" and H[x].nunique() >= 20]:
        bands = {}
        for q in (0.5, 0.9):
            vals = [float(numeric_view(bt[col]).quantile(q)) for bt in batches if numeric_view(bt[col]).notna().sum() >= 50]
            if not vals:
                continue
            ctr = float(np.median(vals))
            if abs(ctr) < 1e-9:                                   # zero-dominated quantile (e.g. tips, tolls): uninformative
                continue
            half = max(c["scale_rel_tol"] * abs(ctr), 4 * float(np.std(vals)))
            bands[q] = (ctr - half, ctr + half)
        if bands:
            invs.append(ScaleInv(col, bands))
    return invs


def mine_invariants(history: list, cfg: dict | None = None, stability: bool = True) -> list[Invariant]:
    """Mine on all history; with `stability`, keep only invariants that also hold on held-out batches
    when mined from the earlier half (so a one-off quirk or an old drift is not turned into a rule)."""
    cfg = cfg or load_config()
    final = _candidates(history, cfg)
    if not stability or len(history) < 2:
        return final
    frac = cfg["miner"].get("stability_train_frac", 0.5)
    k = max(1, min(len(history) - 1, int(round(frac * len(history)))))      # earlier window used to mine, the rest validates
    stable = {i.key() for i in _candidates(history[:k], cfg) if all(not i.check(b).violated for b in history[k:])}
    return [i for i in final if i.key() in stable]


def violations(invs: list[Invariant], df: pd.DataFrame) -> list[tuple[Invariant, InvResult]]:
    out = []
    for i in invs:
        r = i.check(df)
        if r.violated:
            out.append((i, r))
    return out
