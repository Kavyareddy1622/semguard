"""LLM proposer (Ollama) with strict JSON validation, one retry, and a disk cache keyed by (model, prompt, options)."""
from __future__ import annotations
import hashlib, json, time, urllib.request
from pathlib import Path
from interfaces import Proposer, Repair
from harness.config import ROOT, load_config
from proposers.evidence import describe_drift

PROMPT = """You are an expert data repair assistant for SemGuard.

Your task is to identify and repair ALL silent semantic corruption in the incoming batch.

Evidence about the incoming batch compared with clean historical data:
{evidence}

IMPORTANT INSTRUCTIONS:
1. Carefully inspect ALL evidence before proposing a repair.
2. Identify every independent corruption indicated by the evidence.
3. Do not repair only the first or most obvious problem.
4. If multiple different corruptions exist, use the compound template.
5. A compound repair must contain all required repair steps in the correct order.
6. If the verifier rejected a previous repair, carefully analyze its counterexample.
7. Do not repeat a rejected repair unless you have corrected the underlying problem.
8. Use the counterexample to identify the affected column and the type of correction required.
9. Never invent columns. Use only columns present in the evidence.
10. If no repair is necessary, use noop.
11. Do not claim a repair is correct; SemGuard will independently verify it.

Available repair templates:

- unit_scale:
  {"column": str, "factor": number}
  Multiply the column values by the factor.

- null_normalize:
  {"column": str, "sentinel": "" or number}
  Convert a sentinel value representing missing data into a missing value.

- timezone_convert:
  {"columns": [str, ...], "hours": number}
  Add the specified number of hours to the datetime columns.

- code_remap:
  {"column": str, "mapping": {"drifted_code": "restored_code"}}
  Restore changed categorical codes.

- column_swap:
  {"col_a": str, "col_b": str}
  Restore two exchanged columns.

- noop:
  {}
  Use only when no repair is needed.

- compound:
  {"steps": [
    {"template": "unit_scale", "params": {"column": "price", "factor": 0.01}},
    {"template": "code_remap", "params": {"column": "status", "mapping": {"1": "2", "2": "1"}}}
  ]}
  Use when multiple independent repairs are required. Include each repair step in the correct order.
  (The example above uses an unrelated table; use only the columns shown in the evidence.)

OUTPUT REQUIREMENTS:
Return ONLY one valid JSON object.
Do not include Markdown, explanations, or text outside the JSON.

Required output structure:
{"template": "template_name", "params": {}}

{feedback}"""


REQUIRED = {"unit_scale": ["column", "factor"], "null_normalize": ["column", "sentinel"], "timezone_convert": ["columns", "hours"],
            "code_remap": ["column", "mapping"], "column_swap": ["col_a", "col_b"], "noop": [], "compound": ["steps"]}


def validate_repair_json(obj, columns) -> Repair:
    """Raise ValueError unless obj is a well-formed repair over existing columns."""
    if not isinstance(obj, dict) or obj.get("template") not in REQUIRED:
        raise ValueError(f"template must be one of {sorted(REQUIRED)}")
    t, p = obj["template"], obj.get("params") or {}
    for k in REQUIRED[t]:
        if k not in p:
            raise ValueError(f"missing parameter '{k}' for {t}")
    if t == "compound":
        steps = [validate_repair_json(s, columns) for s in p["steps"]]
        return Repair(t, {"steps": [{"template": s.template, "params": s.params} for s in steps]})
    for k in ("column", "col_a", "col_b"):
        if k in p and p[k] not in columns:
            raise ValueError(f"unknown column {p[k]!r}")
    if "columns" in p and not all(c in columns for c in p["columns"]):
        raise ValueError("unknown column in 'columns'")
    for k in ("factor", "hours"):
        if k in p:
            p[k] = float(p[k])
    return Repair(t, p)


def ollama_generate(model: str, prompt: str, host: str, options: dict, timeout: float = 900):
    body = json.dumps({"model": model, "prompt": prompt, "stream": False, "format": "json", "options": options}).encode()
    req = urllib.request.Request(f"{host}/api/generate", body, {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    resp = json.load(urllib.request.urlopen(req, timeout=timeout))
    return resp["response"], time.perf_counter() - t0


class OllamaProposer(Proposer):
    def __init__(self, cfg=None, client=None, model=None):
        self.cfg = cfg or load_config()
        c = self.cfg["llm"]
        self.model = model or c["model"]
        self.name = f"llm_{self.model}"
        self.options = {"temperature": c["temperature"], "seed": c["seed"]}
        self.client = client or (lambda prompt: ollama_generate(self.model, prompt, c["host"], self.options))
        self.cache_dir = ROOT / c["cache_dir"]; self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.last_seconds = 0.0; self.last_cached = False; self.n_calls = 0

    def _ask(self, prompt: str) -> str:
        key = hashlib.sha256(json.dumps([self.model, prompt, self.options], sort_keys=True).encode()).hexdigest()
        f = self.cache_dir / f"{key}.json"
        if f.exists():
            d = json.loads(f.read_text()); self.last_cached, self.last_seconds = True, d["seconds"]
            return d["response"]
        text, secs = self.client(prompt); self.n_calls += 1
        f.write_text(json.dumps({"model": self.model, "prompt": prompt, "response": text, "seconds": secs}, indent=1))
        self.last_cached, self.last_seconds = False, secs
        return text

    def propose(self, instance, feedback: str | None = None) -> Repair:
        fb = f"\nA previous attempt was rejected by the verifier:\n{feedback}\n" if feedback else ""
        prompt = PROMPT.replace("{evidence}", describe_drift(instance, self.cfg)).replace("{feedback}", fb)
        cols = set(instance.drifted_df.columns); err = None
        for attempt in range(2):                                   # one retry on malformed output
            text = self._ask(prompt if attempt == 0 else prompt + f"\nYour last answer was invalid ({err}). Answer again with valid JSON only.\nLast answer: {text[:300]}")
            try:
                return validate_repair_json(json.loads(text), cols)
            except Exception as e:
                err = str(e)
        return Repair("invalid", {"raw": text[:300], "error": err})
