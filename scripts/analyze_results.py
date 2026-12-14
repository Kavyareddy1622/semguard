"""WEEK 4: every statistic and table of the paper, produced by a script.
  python scripts/analyze_results.py                                      # results/results_test.csv -> results/tables/
  python scripts/analyze_results.py --input results/results.csv          # development split (preliminary)
Writes: table1_overall.csv, table2_paired.csv, table3_detectability_class.csv, table3_detectability_cell.csv, table_by_scenario.csv, week4_tables.md"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import warnings; warnings.filterwarnings("ignore")
import pandas as pd
from harness.config import ROOT
from harness import stats

ap = argparse.ArgumentParser()
ap.add_argument("--input", default="results/results_test.csv"); ap.add_argument("--out", default="results/tables")
ap.add_argument("--ref", default="SemGuard"); ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--mcnemar-proposer", default=None, help="oracle used for McNemar (default: the weakest, e.g. oracle_p0.5, which has the most wrong repairs)")
ap.add_argument("--keep-d8-in-d", action="store_true", help="do not report the contaminated-history scenario (D8) as its own class H")
ap.add_argument("--only", nargs="+", default=None, help="keep only these scenarios, e.g. --only D1 D2 D3 D4 D5 D6")
ap.add_argument("--exclude", nargs="+", default=None, help="drop these scenarios, e.g. --exclude D8")
a = ap.parse_args()
df = pd.read_csv(ROOT / a.input)
if a.only:
    df = df[df.scenario.isin(a.only)]
if a.exclude:
    df = df[~df.scenario.isin(a.exclude)]; out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True); pd.set_option("display.width", 220)
split = ",".join(sorted(df["split"].astype(str).unique())) if "split" in df else "?"
if "det_class" in df and not a.keep_d8_in_d:                    # D8: every history-based gate may block everything because the HISTORY is bad; that is not detection
    df["det_class"] = df["det_class"].where(df.scenario != "D8", "H")
counts = stats.instance_counts(df)
t1 = stats.overall_table(counts, a.boot, a.seed)
t2 = stats.paired_table(counts, df, a.ref, B=a.boot, seed=a.seed, proposer=a.mcnemar_proposer)
t3c = stats.detectability_table(df, ("det_class",), a.boot, a.seed)
t3x = stats.detectability_table(df, ("scenario", "variant"), a.boot, a.seed) if "variant" in df else pd.DataFrame()
t4 = stats.by_scenario_table(counts)
for name, t in [("table1_overall", t1), ("table2_paired", t2), ("table3_detectability_class", t3c), ("table3_detectability_cell", t3x), ("table_by_scenario", t4)]:
    t.to_csv(out / f"{name}.csv", index=False)

scen = ",".join(sorted(df.scenario.unique()))
md = [f"# Week 4 tables (split: {split}; scenarios: {scen}; {t1.instances.iloc[0]} instances; 95% cluster-bootstrap CIs, B={a.boot})\n",
      "## Table 1. Overall (pooled) metrics\n", "| Gate | WrongAccept | CorrectBlocked | SCR | FPR | Escalation |", "|---|---|---|---|---|---|"]
for r in t1.itertuples():
    md.append(f"| {r.gate} | {stats.fmt(r.WrongAccept, r.WrongAccept_lo, r.WrongAccept_hi)} | {stats.fmt(r.CorrectBlocked, r.CorrectBlocked_lo, r.CorrectBlocked_hi)} | "
              f"{stats.fmt(r.SCR, r.SCR_lo, r.SCR_hi)} | {stats.fmt(r.FPR, r.FPR_lo, r.FPR_hi)} | {stats.fmt(r.Escalation, r.Escalation_lo, r.Escalation_hi)} |")
md += [f"\n## Table 2. {a.ref} versus each gate (negative difference = {a.ref} better). Holm-adjusted p-values.\n",
       "| Comparison | dWrongAccept [CI] | p (boot, Holm) | McNemar only-ref/only-other, p (Holm) | dCorrectBlocked [CI] | p (boot, Holm) | Latency median diff (s), Wilcoxon p (Holm) |", "|---|---|---|---|---|---|---|"]
for r in t2.itertuples():
    md.append(f"| {r.comparison} | {stats.fmt(r.dWrongAccept, r.dWrongAccept_lo, r.dWrongAccept_hi)} | {r.dWrongAccept_p_boot:.3f}, {r.dWrongAccept_p_boot_holm:.3f} | "
              f"{r.mcnemar_ref_only}/{r.mcnemar_other_only}, {r.mcnemar_p:.3f} ({r.mcnemar_p_holm:.3f}) | {stats.fmt(r.dCorrectBlocked, r.dCorrectBlocked_lo, r.dCorrectBlocked_hi)} | "
              f"{r.dCorrectBlocked_p_boot:.3f}, {r.dCorrectBlocked_p_boot_holm:.3f} | {r.latency_median_diff_s:.2f}, {r.latency_wilcoxon_p:.3g} ({r.latency_wilcoxon_p_holm:.3g}) |")
md += ["\n## Table 3. Observed detectability: P(gate blocks a WRONG repair), by provisional class (H = contaminated history, reported separately)\n", "| Class | " + " | ".join(sorted(t3c.gate.unique())) + " |", "|---|" + "---|" * t3c.gate.nunique()]
for c, g in t3c.groupby("det_class"):
    row = {r.gate: stats.fmt(r.DetectWrong, r.lo, r.hi, 2) for r in g.itertuples()}
    md.append(f"| {c} ({int(g.wrong_repairs.iloc[0])} wrong repairs for {g.gate.iloc[0]}) | " + " | ".join(row.get(x, "") for x in sorted(t3c.gate.unique())) + " |")
(out / "week4_tables.md").write_text("\n".join(md) + "\n")
print("\n".join(md)); print(f"\nWrote {out}")
