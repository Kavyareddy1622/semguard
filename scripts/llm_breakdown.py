"""What did the local LLM propose, and what did each gate decide? (reads results/llm_first20.csv)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
d = pd.read_csv(Path(__file__).resolve().parent.parent / "results" / "llm_first20.csv"); pd.set_option("display.width", 200)
b0 = d[d.gate == "B0"]
print("Correct proposals per scenario (B0 = no verification):")
print(b0.groupby("scenario").repair_correct.agg(["sum", "count"]).rename(columns={"sum": "correct", "count": "n"}).to_string())
print(f"\nOverall: {int(b0.repair_correct.sum())}/{len(b0)} proposals were correct\n")
print("Templates proposed per scenario:"); print(pd.crosstab(b0.scenario, b0.repair_template).to_string())
w = d[~d.repair_correct]
print("\nWRONG proposals each gate ACCEPTED (silent corruption), by scenario:")
print(w[w.action == "accept"].groupby(["scenario", "gate"]).size().unstack(fill_value=0).to_string())
