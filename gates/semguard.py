"""The SemGuard gate: deterministic acceptance by mined relational invariants + joint category-numeric test
+ metamorphic relations. No LLM, no tuned confidence score. Switches exist for ablations (Week 4)."""
from interfaces import Gate, Decision
from harness.config import load_config
from harness.templates import apply_repair
from invariants.cache import get_models
from invariants.miner import violations
from gates.metamorphic import run_metamorphic
from invariants.health import history_inconsistent


def failing_rows(inv, df, n: int = 3) -> list[dict]:
    mk = inv.mask(df)
    if mk is None or not mk.any():
        return []
    cols = [c for c in inv.cols() if c in df.columns][:6]
    rows = df.loc[mk, cols].head(n)
    return [{k: (v.isoformat() if hasattr(v, "isoformat") else (v.item() if hasattr(v, "item") else v)) for k, v in r.items()} for r in rows.to_dict("records")]


class SemGuardGate(Gate):
    def __init__(self, cfg=None, families=None, use_joint=True, use_metamorphic=None, use_stability=None, use_history_health=None, name="SemGuard"):
        self.cfg = cfg or load_config()
        sg = self.cfg.get("semguard", {})
        use_metamorphic = sg.get("use_metamorphic", True) if use_metamorphic is None else use_metamorphic
        use_stability = sg.get("use_stability", True) if use_stability is None else use_stability
        self.use_health = sg.get("history_health", sg.get("use_history_health", True)) if use_history_health is None else use_history_health
        self.max_ratio = float(sg.get("history_max_q90_ratio", sg.get("history_scale_ratio", 10.0)))     # both key spellings are accepted
        self.families, self.use_joint, self.use_meta, self.use_stab, self.name = families, use_joint, use_metamorphic, use_stability, name

    def decide(self, repair, drifted_df, history):
        if self.use_health:                                       # a contaminated history cannot justify any repair: escalate to a human
            bad, col, ratio = history_inconsistent(history, self.max_ratio)
            if bad:
                return Decision("escalate", f"history unreliable: batch scale of {col} varies {ratio:.3g}x",
                                {"history_health": True, "column": col, "ratio": round(ratio, 3), "threshold": self.max_ratio})
        try:
            out = apply_repair(drifted_df, repair)
        except Exception as e:
            return Decision("reject", f"repair failed to execute: {e}", {"metamorphic": "executes", "message": str(e)})
        if self.use_meta:
            fails = run_metamorphic(repair, drifted_df)
            if fails:
                return Decision("reject", f"metamorphic relation failed: {fails[0]['relation']}", {"metamorphic": fails[0]["relation"], "message": fails[0]["message"]})
        invs, joint = get_models(history, self.cfg, self.use_stab)
        if self.families is not None:
            invs = [i for i in invs if i.family in self.families]
        viol = sorted(violations(invs, out), key=lambda t: (t[0].mask(out) is None, -t[1].rate))   # prefer violations that can show failing rows
        if viol:
            inv, res = viol[0]
            return Decision("reject", f"invariant violated: {inv.name}",
                            {"invariant": inv.name, "family": inv.family, "message": res.message, "rate": round(res.rate, 4),
                             "rows": failing_rows(inv, out), "n_violated": len(viol)})
        if self.use_joint:
            found = joint.check(out)
            if found:
                found.sort(key=lambda f: (f.kind != "relabel", -f.effect))
                return Decision("reject", f"joint test: {found[0].message}", found[0].as_counterexample())
        if not invs and not (self.use_joint and joint.pairs):
            return Decision("escalate", "no usable invariants (cold start or unstable history)")
        return Decision("accept", f"{len(invs)} invariants and {len(joint.pairs) if self.use_joint else 0} joint pairs hold")
