import sys
from pathlib import Path
import pandas as pd
d = pd.read_csv(Path(__file__).resolve().parent.parent / "results" / "results.csv")
x = d[(d.gate == "B1") & d.repair_correct & (d.action != "accept")]
print(len(x), "correct repairs blocked by B1")
print(x.reason.str[:90].value_counts().to_string())