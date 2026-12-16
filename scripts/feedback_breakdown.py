"""Everything about the feedback experiment in one printout (nothing is cut off): all three arms, which instances changed, and what the LLM proposed.
  python scripts/feedback_breakdown.py [results/feedback_experiment.csv]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from harness.config import ROOT
from harness.feedback_experiment import summarize_arms

d = pd.read_csv(ROOT / (sys.argv[1] if len(sys.argv) > 1 else "results/feedback_experiment.csv")); pd.set_option("display.width", 240, "display.max_colwidth", 120)
print(f"{d.groupby(['scenario', 'seed']).ngroups} instances\n"); print("== Arms =="); print(summarize_arms(d).round(3).to_string(index=False))
d["outcome"] = d.status + d.final_correct.map({True: "/correct", False: "/WRONG"}).fillna("")
w = d.pivot_table(index=["scenario", "seed"], columns="feedback_mode", values="outcome", aggfunc="first")
changed = w[w.nunique(axis=1) > 1]
print(f"\n== Instances where the feedback mode changed the outcome ({len(changed)}) =="); print(changed.to_string() if len(changed) else "none")
if "first_repair" in d:
    f = d[d.feedback_mode == "none"].set_index(["scenario", "seed"]); print("\n== First proposal vs verdict, per scenario (what the model actually proposed) ==")
    for sc, g in f.groupby(level=0):
        print(f"\n{sc}: first attempt rejected {int((g.first_action == 'reject').sum())}/{len(g)}")
        print(g.groupby(["first_repair", "first_action"]).size().sort_values(ascending=False).head(4).to_string())
    print("\n== Retries that recovered a correct repair: first -> final =="); r = d[d.recovered]
    print(r[["scenario", "seed", "feedback_mode", "first_repair", "final_repair"]].to_string(index=False) if len(r) else "none")
else:
    print("\n(this CSV has no first_repair/final_repair columns: rerun scripts/run_feedback_experiment.py without --resume; LLM outputs are cached)")
