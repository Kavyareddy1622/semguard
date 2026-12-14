"""Task 8 / Week 3: instances through the local 3B model (use --n 120 --seed-start 100 for the larger subsample). Every output is cached in cache/llm/ (rerun = instant).
  python scripts/run_llm_first20.py                      # needs: ollama serve  +  ollama pull qwen2.5-coder:3b
  python scripts/run_llm_first20.py --model qwen2.5-coder:1.5b --n 10"""
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from harness.config import ROOT, load_config
from harness.runner import evaluate_repair
from harness.metrics import summarize
from scenarios.data_loading import load_taxi
from scenarios.generators import build_instance
from proposers.llm import OllamaProposer
from gates import make_gates

ap = argparse.ArgumentParser(); ap.add_argument("--model", default=None); ap.add_argument("--n", type=int, default=20)
ap.add_argument("--scenarios", nargs="+", default=["D1", "D2", "D3", "D4", "D5"])
ap.add_argument("--seed-start", type=int, default=None, help="first seed (default: the dev split start)")
ap.add_argument("--out", default="results/llm_first20.csv"); a = ap.parse_args()
cfg = load_config(); base = load_taxi(cfg); prop = OllamaProposer(cfg, model=a.model); gates = make_gates(None, cfg)
rows, k = [], 0
for i in range(a.n):
    sid = a.scenarios[i % len(a.scenarios)]; seed = (a.seed_start if a.seed_start is not None else cfg["grid"]["dev_seed_start"]) + i
    inst = build_instance(sid, base, seed, **cfg["instance"])
    t0 = time.time()
    try:
        rep = prop.propose(inst)
    except Exception as e:
        sys.exit(f"LLM call failed ({e}). Is Ollama running?  ->  ollama serve")
    print(f"[{i + 1}/{a.n}] {sid} seed={seed} -> {rep.template} {rep.params} ({'cached' if prop.last_cached else f'{time.time() - t0:.0f}s'})", flush=True)
    for r in evaluate_repair(inst, rep, gates):
        rows.append({**r, "split": "dev", "seed": seed, "det_class": inst.det_class, "proposer": prop.name, "variant": ""})
df = pd.DataFrame(rows); out = ROOT / a.out; out.parent.mkdir(parents=True, exist_ok=True); df.to_csv(out, index=False)
one = df[df.gate == "B0"]
print(f"\nLLM proposed a CORRECT repair for {int(one.repair_correct.sum())}/{len(one)} instances. Wrote {out}\n")
print(summarize(df, by=("gate",)).round(3).to_string(index=False))
