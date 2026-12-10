"""Task 7: time one repair with a local model.
Setup (once):  install Ollama from ollama.com, then:  ollama pull qwen2.5-coder:3b
Run:           python proposers/time_ollama.py            (add --model qwen2.5-coder:1.5b if too slow)"""
import argparse, json, sys, time, urllib.request
from pathlib import Path

PROMPT = """You repair silent data drift. Evidence: column 'fare_amount' mean is 100x larger than in history.
Allowed templates: unit_scale(column, factor), null_normalize(column, sentinel), timezone_convert(columns, hours),
code_remap(column, mapping), column_swap(col_a, col_b).
Answer ONLY with JSON: {"template": "...", "params": {...}}"""

ap = argparse.ArgumentParser(); ap.add_argument("--model", default="qwen2.5-coder:3b"); a = ap.parse_args()
body = json.dumps({"model": a.model, "prompt": PROMPT, "stream": False, "format": "json",
                   "options": {"temperature": 0, "seed": 42}}).encode()
req = urllib.request.Request("http://localhost:11434/api/generate", body, {"Content-Type": "application/json"})
t0 = time.perf_counter()
try:
    resp = json.load(urllib.request.urlopen(req, timeout=600))
except Exception as e:
    sys.exit(f"Could not reach Ollama ({e}). Is it running? Try: ollama serve")
dt = time.perf_counter() - t0
print("Model output:", resp["response"]); print(f"Seconds per repair: {dt:.1f}")
note = Path(__file__).resolve().parent.parent / "paper" / "seconds_per_repair.md"
note.write_text(f"# Seconds per repair\n\n- Model: {a.model}\n- Seconds: {dt:.1f}\n- Machine: (fill in CPU / RAM)\n- Output: `{resp['response'].strip()}`\n")
print("Wrote", note)
