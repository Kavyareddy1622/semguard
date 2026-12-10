import json, sys
import pandas as pd
from interfaces import Repair
from harness.templates import apply_repair

if __name__ == "__main__":
    src, rep, dst = sys.argv[1:4]
    df = pd.read_parquet(src)
    d = json.load(open(rep))
    apply_repair(df, Repair(d["template"], d["params"])).to_parquet(dst)
