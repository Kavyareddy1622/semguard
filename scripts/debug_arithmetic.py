"""Why is (or isn't) the arithmetic invariant kept? Prints, per history split, what was mined and the stability outcome."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import warnings; warnings.filterwarnings("ignore")
from harness.config import load_config
from scenarios.data_loading import load_taxi
from scenarios.generators import split_batches
from invariants import miner

cfg = load_config(); base = load_taxi(cfg, allow_synthetic=False)
for seed in [cfg["seed"], 1, 2, 3, 4]:
    hist, _ = split_batches(base, seed, cfg["instance"]["batch_size"], cfg["instance"]["n_history"])
    k = (len(hist) + 1) // 2
    allh = [i for i in miner._candidates(hist, cfg) if i.family == "arithmetic"]
    tr = [i for i in miner._candidates(hist[:k], cfg) if i.family == "arithmetic"]
    print(f"seed {seed}: mined on all history={len(allh)}, on train half={len(tr)}")
    for i in tr:
        rates = [round(i.check(b).rate, 3) for b in hist[k:]]
        print(f"   {i.target}: holdout violation rates {rates}, allowed {i.max_rate:.2f}, kept={all(not i.check(b).violated for b in hist[k:])}")
