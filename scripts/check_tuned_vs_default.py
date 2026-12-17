"""Does the dev-tuned recommendation matter on the TEST split? Every gate with a recommendation in results/tuned_thresholds.yaml is evaluated twice,
with its default thresholds and with the tuned values (chosen on DEV seeds only). SENSITIVITY ANALYSIS: it does not replace the frozen main results.
  python scripts/check_tuned_vs_default.py --n 200 --workers 4"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, yaml
from scipy.stats import binomtest
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.proportion import proportion_confint
import tune_thresholds as t
from harness.config import ROOT, load_config
from scenarios.generators import ALL_SCENARIOS

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=200); ap.add_argument("--workers", type=int, default=1); ap.add_argument("--fresh", action="store_true"); a = ap.parse_args()
    cfg = load_config(); rec = yaml.safe_load((ROOT / "results" / "tuned_thresholds.yaml").read_text()) or {}
    gate_of = {"b2": "B2", "b3": "B3", "b4": "B4", "joint": "SemGuard", "miner": "SemGuard", "semguard": "SemGuard"}
    over = {}
    for sec, kv in rec.items():
        for k, v in kv.items():
            over.setdefault(gate_of[sec], {})[(sec, k)] = v
    if not over:
        sys.exit("results/tuned_thresholds.yaml has no recommendations: the defaults were kept, nothing to compare.")
    print("Tuned values recommended on dev seeds:", {g: {f'{s}.{k}': v for (s, k), v in o.items()} for g, o in over.items()}, "\nconfig.yaml values:", {g: {f'{s}.{k}': cfg[s][k] for (s, k) in o} for g, o in over.items()})
    plan = [(f"{g}|{kind}", g, {} if kind == "default" else dict(o)) for g, o in over.items() for kind in ("default", "tuned")]
    start = cfg["grid"]["test_seed_start"]; ck = ROOT / "results" / "check_tuned_ckpt.csv"
    if a.fresh:
        ck.unlink(missing_ok=True)
    d = t.run_plan(plan, ALL_SCENARIOS, range(start, start + a.n), cfg, a.workers, ck)
    rows = []
    for lab, s in d.groupby("label"):
        c, w = s[s.scenario != "D8"], s
        bk, nb = int((c.on_correct != "accept").sum()), len(c); lk, nl = int((w.on_wrong == "accept").sum()), len(w)
        rows.append(dict(config=lab, block_correct_D1_D7=f"{bk}/{nb} = {bk / nb:.3f} [{proportion_confint(bk, nb, method='wilson')[0]:.3f}, {proportion_confint(bk, nb, method='wilson')[1]:.3f}]",
                         accept_wrong_D1_D8=f"{lk}/{nl} = {lk / nl:.3f} [{proportion_confint(lk, nl, method='wilson')[0]:.3f}, {proportion_confint(lk, nl, method='wilson')[1]:.3f}]"))
    pd.set_option("display.width", 220); print("\n" + pd.DataFrame(rows).to_string(index=False))
    for g in over:
        x = d[d.label == f"{g}|default"].set_index(["scenario", "seed"]); y = d[d.label == f"{g}|tuned"].set_index(["scenario", "seed"]); j = x.index.intersection(y.index)
        a_, b_ = (x.loc[j, "on_wrong"] == "accept"), (y.loc[j, "on_wrong"] == "accept"); n10, n01 = int((a_ & ~b_).sum()), int((~a_ & b_).sum())
        p = mcnemar([[int((a_ & b_).sum()), n10], [n01, int((~a_ & ~b_).sum())]], exact=True).pvalue if n10 + n01 else 1.0
        print(f"{g}: wrong repairs accepted only by default = {n10}, only by tuned = {n01}, McNemar p = {p:.3f}")


if __name__ == "__main__":
    main()