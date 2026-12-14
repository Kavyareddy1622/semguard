"""WEEK 3-4, plan task 6 / Figure 2: compare NO retry, GENERIC feedback and INVARIANT-derived feedback.
  python scripts/run_feedback_experiment.py --n 40 --seed-start 100                  # local LLM (needs `ollama serve`); the first attempt is cached
  python scripts/run_feedback_experiment.py --proposer oracle --p 0.5 --n 20         # control: an oracle that IGNORES feedback cannot benefit from it
Resumable: finished (scenario, seed) pairs are skipped. Use seeds from the DEV split for exploration and the TEST split for the final run."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import warnings; warnings.filterwarnings("ignore")
import pandas as pd
from harness.config import ROOT, load_config
from harness.feedback_experiment import evaluate_arms, summarize_arms
from harness.safeio import append_csv_safe, read_csv_safe
from scenarios.data_loading import load_taxi
from scenarios.generators import build_instance
from gates.semguard import SemGuardGate

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20, help="instances in total, cycling through --scenarios")
ap.add_argument("--scenarios", nargs="+", default=["D1", "D2", "D3", "D4", "D5", "D6"])
ap.add_argument("--seed-start", type=int, default=100); ap.add_argument("--retries", type=int, default=1)
ap.add_argument("--proposer", choices=["llm", "oracle"], default="llm"); ap.add_argument("--model", default=None); ap.add_argument("--p", type=float, default=0.5)
ap.add_argument("--out", default="results/feedback_experiment.csv"); ap.add_argument("--resume", action="store_true")
a = ap.parse_args()
cfg = load_config(); base = load_taxi(cfg); verifier = SemGuardGate(cfg)
if a.proposer == "llm":
    from proposers.llm import OllamaProposer
    prop = OllamaProposer(cfg, model=a.model)
else:
    from proposers.oracle import OracleProposer
    prop = OracleProposer(a.p, cfg["seed"])
out = ROOT / a.out; out.parent.mkdir(parents=True, exist_ok=True)
done = set()
if out.exists() and a.resume:
    prior = read_csv_safe(out); done = set(zip(prior.scenario, prior.seed))
elif out.exists():
    out.unlink()
for i in range(a.n):
    sid, seed = a.scenarios[i % len(a.scenarios)], a.seed_start + i
    if (sid, seed) in done:
        continue
    inst = build_instance(sid, base, seed, **cfg["instance"])
    try:
        rows = evaluate_arms(inst, prop, verifier, a.retries)
    except Exception as e:
        sys.exit(f"stopped at {sid} seed {seed}: {type(e).__name__}: {e}  (LLM runs need Ollama: `ollama serve`)")
    append_csv_safe(pd.DataFrame(rows), out)
    print(f"[{i + 1}/{a.n}] {sid} seed={seed}: " + ", ".join(f"{r['feedback_mode']}={r['status']}{'/ok' if r['final_correct'] else ''}" for r in rows), flush=True)
df = read_csv_safe(out); pd.set_option("display.width", 200)
print("\n== Feedback arms (rates over instances) =="); print(summarize_arms(df).round(3).to_string(index=False))
