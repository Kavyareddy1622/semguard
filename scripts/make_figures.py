"""WEEK 4: every figure of the paper, produced by a script (nothing is drawn by hand).
  python scripts/make_figures.py --grid results/results_test.csv --ablation results/ablation_test.csv --feedback results/feedback_experiment.csv
Fig 1  ablation of SemDriftGuard components (WrongAccept and CorrectBlocked with 95% cluster-bootstrap CIs)
Fig 2a effect of proposer strength (oracle accuracy) on WrongAccept, per gate
Fig 2b feedback arms (no retry / generic / invariant-derived) from run_feedback_experiment.py
Missing inputs are skipped with a message."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import warnings; warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from statsmodels.stats.proportion import proportion_confint
from harness.config import ROOT
from harness import stats
from harness.feedback_experiment import summarize_arms

DISPLAY_NAMES = {"SemGuard": "SemDriftGuard"}


def rename_display(series):
    return series.astype(str).str.replace("SemGuard", "SemDriftGuard", regex=False)


ap = argparse.ArgumentParser()
ap.add_argument("--grid", default="results/results_test.csv"); ap.add_argument("--ablation", default="results/ablation_test.csv")
ap.add_argument("--feedback", default="results/feedback_experiment.csv"); ap.add_argument("--out", default="results/figures"); ap.add_argument("--boot", type=int, default=1000)
a = ap.parse_args(); out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def load(path):
    p = ROOT / path
    if not p.exists():
        print(f"  skipped (missing): {path}"); return None
    return pd.read_csv(p)


# ---- Figure 1: ablation
ab = load(a.ablation)
if ab is not None:
    t = stats.overall_table(stats.instance_counts(ab), a.boot).sort_values("WrongAccept", ascending=False).reset_index(drop=True)
    t["gate"] = rename_display(t["gate"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.38 * len(t) + 1.6), sharey=True)
    for ax, m, title in [(axes[0], "WrongAccept", "Wrong repairs accepted (lower is better)"), (axes[1], "CorrectBlocked", "Correct repairs blocked (lower is better)")]:
        est, lo, hi = t[m].to_numpy(), t[m + "_lo"].to_numpy(), t[m + "_hi"].to_numpy()
        colors = ["#1f6f8b" if "full" in g else "#9aa5b1" for g in t.gate]
        ax.barh(range(len(t)), est, xerr=[est - lo, hi - est], color=colors, ecolor="black", capsize=2)
        ax.set_title(title); ax.set_xlabel(m)
    axes[0].set_yticks(range(len(t))); axes[0].set_yticklabels(t.gate); axes[0].invert_yaxis()
    fig.suptitle("Figure 1. Ablation of SemDriftGuard components (95% cluster-bootstrap CI)"); fig.tight_layout(); fig.savefig(out / "fig1_ablation.png", dpi=200); plt.close(fig)
    t.to_csv(out / "fig1_ablation_data.csv", index=False); print("  wrote fig1_ablation.png")

# ---- Figure 2a: proposer strength
gr = load(a.grid)
if gr is not None and gr.proposer.nunique() > 1:
    gr["acc"] = gr.proposer.str.extract(r"p([0-9.]+)$")[0].astype(float); rows = []
    for acc, g in gr.groupby("acc"):
        o = stats.overall_table(stats.instance_counts(g), a.boot)[["gate", "WrongAccept", "WrongAccept_lo", "WrongAccept_hi"]]; o["acc"] = acc; rows.append(o)
    d = pd.concat(rows)
    d["gate"] = d["gate"].replace(DISPLAY_NAMES)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for gate, g in d.groupby("gate"):
        g = g.sort_values("acc"); ax.plot(g.acc, g.WrongAccept, marker="o", label=gate, lw=2.5 if gate == "SemDriftGuard" else 1.2)
        ax.fill_between(g.acc, g.WrongAccept_lo, g.WrongAccept_hi, alpha=0.12)
    ax.set_xlabel("proposer accuracy (oracle p)"); ax.set_ylabel("WrongAccept"); ax.legend(ncol=2, frameon=False)
    ax.set_title("Figure 2a. Wrong repairs accepted vs proposer strength"); fig.tight_layout(); fig.savefig(out / "fig2a_proposer_strength.png", dpi=200); plt.close(fig)
    d.to_csv(out / "fig2a_data.csv", index=False); print("  wrote fig2a_proposer_strength.png")

# ---- Figure 2b: feedback arms
fb = load(a.feedback)
if fb is not None:
    s = summarize_arms(fb); n = int(s.instances.iloc[0]); fig, ax = plt.subplots(figsize=(6.5, 4)); w = 0.25; x = np.arange(len(s))
    for k, (col, label) in enumerate([("accepted_correct", "accepted and correct"), ("silent_corruption", "accepted but WRONG"), ("escalated", "escalated to a human")]):
        p = s[col].to_numpy(); lo, hi = proportion_confint((p * n).round(), n, method="wilson")
        ax.bar(x + (k - 1) * w, p, w, yerr=[p - lo, hi - p], capsize=2, label=label)
    ax.set_xticks(x); ax.set_xticklabels(["no retry (N=0)" if m == "none" else m for m in s.feedback_mode]); ax.set_ylabel(f"share of instances (n={n})")
    ax.legend(frameon=False); ax.set_title("Figure 2b. Counterexample feedback (Wilson 95% CI)"); fig.tight_layout(); fig.savefig(out / "fig2b_feedback.png", dpi=200); plt.close(fig)
    s.to_csv(out / "fig2b_data.csv", index=False); print("  wrote fig2b_feedback.png")
print(f"\nFigures in {out}")
