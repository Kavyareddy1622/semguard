"""Week 4 statistics.
Unit of resampling = the INSTANCE (scenario, seed): the three oracle accuracies and every gate see the same instance, so resampling single
decisions would pretend we have ~3x more independent evidence than we do. All CIs below are 95% percentile CIs of a cluster bootstrap.
Metrics (all POOLED, never an average of per-cell ratios; a ratio with no accepted repair is NaN, not 0):
  WrongAccept = P(accepted and wrong)      CorrectBlocked = P(blocked and correct)    SCR = P(wrong | accepted)    FPR = P(blocked | correct)
  DetectWrong = P(blocked | wrong)         Escalation = P(escalate)"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

COUNT_COLS = ["n", "accepted", "wrong_accept", "correct", "blocked_correct", "wrong", "blocked_wrong", "escalated"]
METRICS = ["WrongAccept", "CorrectBlocked", "SCR", "FPR", "DetectWrong", "Escalation"]


def instance_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Additive counts per (gate, scenario, seed)."""
    d = df.copy(); acc = d["action"] == "accept"; cor = d["repair_correct"].astype(bool)
    d["n"] = 1.0; d["accepted"] = acc; d["wrong_accept"] = acc & ~cor; d["correct"] = cor; d["blocked_correct"] = ~acc & cor
    d["wrong"] = ~cor; d["blocked_wrong"] = ~acc & ~cor; d["escalated"] = d["action"] == "escalate"
    return d.groupby(["gate", "scenario", "seed"])[COUNT_COLS].sum().astype(float).reset_index()


def metrics_from_sums(S) -> dict:
    """S[..., 8] in COUNT_COLS order -> dict of metric arrays (NaN when the denominator is 0)."""
    S = np.asarray(S, float); n, acc, wa, cor, bc, wr, bw, esc = (S[..., i] for i in range(8))
    ratio = lambda a, b: np.where(b > 0, a / np.maximum(b, 1e-12), np.nan)
    return {"WrongAccept": ratio(wa, n), "CorrectBlocked": ratio(bc, n), "SCR": ratio(wa, acc), "FPR": ratio(bc, cor),
            "DetectWrong": ratio(bw, wr), "Escalation": ratio(esc, n)}


def _aligned(counts: pd.DataFrame, gates=None):
    """Matrices (n_instances x 8) per gate over the instances present for ALL gates."""
    gates = list(gates or counts.gate.unique())
    keys = None
    for g in gates:
        k = set(map(tuple, counts[counts.gate == g][["scenario", "seed"]].to_numpy()))
        keys = k if keys is None else keys & k
    keys = sorted(keys)
    idx = pd.MultiIndex.from_tuples(keys, names=["scenario", "seed"])
    return {g: counts[counts.gate == g].set_index(["scenario", "seed"]).loc[idx, COUNT_COLS].to_numpy() for g in gates}, keys


def _weights(n_inst: int, B: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).multinomial(n_inst, np.full(n_inst, 1.0 / n_inst), size=B).astype(float)


def _ci(x):
    x = np.asarray(x, float)
    return (np.nan, np.nan) if np.all(np.isnan(x)) else tuple(np.nanpercentile(x, [2.5, 97.5]))


def overall_table(counts: pd.DataFrame, B: int = 2000, seed: int = 0) -> pd.DataFrame:
    mats, keys = _aligned(counts); W = _weights(len(keys), B, seed); rows = []
    for g, M in mats.items():
        est = metrics_from_sums(M.sum(0)); boot = metrics_from_sums(W @ M)
        r = {"gate": g, "instances": len(keys), "decisions": int(M[:, 0].sum())}
        for m in METRICS:
            lo, hi = _ci(boot[m]); r[m], r[m + "_lo"], r[m + "_hi"] = float(est[m]), lo, hi
        rows.append(r)
    return pd.DataFrame(rows)


def paired_table(counts: pd.DataFrame, df: pd.DataFrame, ref: str = "SemGuard", metrics=("WrongAccept", "CorrectBlocked"),
                 B: int = 2000, seed: int = 0, proposer: str | None = None) -> pd.DataFrame:
    """ref minus every other gate: risk difference with cluster-bootstrap CI and p-value, exact McNemar (one accuracy level, to avoid
    pseudo-replication), Wilcoxon on per-instance latency, and Holm-adjusted p-values within each family of tests."""
    mats, keys = _aligned(counts); W = _weights(len(keys), B, seed); others = [g for g in mats if g != ref]; rows = []
    prop = proposer or sorted(df.proposer.unique())[0]                    # the weakest oracle: it proposes the most wrong repairs, hence the most events
    for g in others:
        r = {"comparison": f"{ref} - {g}"}
        for m in metrics:
            est = metrics_from_sums(mats[ref].sum(0))[m] - metrics_from_sums(mats[g].sum(0))[m]
            b = metrics_from_sums(W @ mats[ref])[m] - metrics_from_sums(W @ mats[g])[m]; b = b[~np.isnan(b)]
            lo, hi = _ci(b); p = min(1.0, 2 * (min((b <= 0).sum(), (b >= 0).sum()) + 1) / (len(b) + 1)) if len(b) else np.nan
            r[f"d{m}"], r[f"d{m}_lo"], r[f"d{m}_hi"], r[f"d{m}_p_boot"] = float(est), lo, hi, p
        a = _wrong_accept_vector(df, ref, prop); o = _wrong_accept_vector(df, g, prop); j = a.index.intersection(o.index); a, o = a[j], o[j]
        b10, b01 = int((a & ~o).sum()), int((~a & o).sum())
        r["mcnemar_ref_only"], r["mcnemar_other_only"], r["mcnemar_proposer"] = b10, b01, prop
        r["mcnemar_p"] = float(mcnemar([[int((a & o).sum()), b10], [b01, int((~a & ~o).sum())]], exact=True).pvalue) if (b10 + b01) else 1.0
        la = df[df.gate == ref].groupby(["scenario", "seed"]).latency_s.mean(); lo_ = df[df.gate == g].groupby(["scenario", "seed"]).latency_s.mean()
        diff = (la - lo_).dropna()
        r["latency_median_diff_s"] = float(diff.median()) if len(diff) else np.nan
        r["latency_wilcoxon_p"] = float(wilcoxon(diff).pvalue) if len(diff) and (diff != 0).any() else 1.0
        rows.append(r)
    t = pd.DataFrame(rows)
    for col in [f"d{m}_p_boot" for m in metrics] + ["mcnemar_p", "latency_wilcoxon_p"]:
        t[col + "_holm"] = multipletests(t[col].fillna(1.0), method="holm")[1]          # Holm across the baselines, per family of tests
    return t


def _wrong_accept_vector(df, gate, proposer) -> pd.Series:
    d = df[(df.gate == gate) & (df.proposer == proposer)]
    return ((d.action == "accept") & ~d.repair_correct.astype(bool)).groupby([d.scenario, d.seed]).any()


def detectability_table(df: pd.DataFrame, by=("det_class",), B: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Observed detectability = P(gate blocks a WRONG repair) per class (or per scenario/variant cell), with cluster-bootstrap CI."""
    d = df.copy(); acc = d["action"] == "accept"; cor = d["repair_correct"].astype(bool); d["wrong"] = ~cor; d["blocked_wrong"] = ~acc & ~cor
    rows = []
    for key, g in d.groupby(list(by)):
        key = key if isinstance(key, tuple) else (key,)
        inst = g.groupby(["gate", "scenario", "seed"])[["wrong", "blocked_wrong"]].sum().reset_index()
        for gate, gi in inst.groupby("gate"):
            M = gi[["wrong", "blocked_wrong"]].to_numpy(float); W = _weights(len(M), B, seed); S = M.sum(0)
            est = S[1] / S[0] if S[0] > 0 else np.nan
            bw = W @ M; boot = np.where(bw[:, 0] > 0, bw[:, 1] / np.maximum(bw[:, 0], 1e-12), np.nan); lo, hi = _ci(boot)
            rows.append({**dict(zip(by, key)), "gate": gate, "instances": len(M), "wrong_repairs": int(S[0]), "DetectWrong": est, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def by_scenario_table(counts: pd.DataFrame) -> pd.DataFrame:
    g = counts.groupby(["scenario", "gate"])[COUNT_COLS].sum().reset_index(); m = metrics_from_sums(g[COUNT_COLS].to_numpy())
    return g[["scenario", "gate"]].assign(**{k: m[k] for k in ("WrongAccept", "CorrectBlocked", "SCR", "Escalation")})


def fmt(est, lo, hi, nd=3) -> str:
    return "n/a" if pd.isna(est) else f"{est:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"
