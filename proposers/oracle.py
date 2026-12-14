"""Oracle proposer: right with probability p, otherwise a plausible WRONG repair (wrong factor / offset / map / pair)."""
from itertools import combinations
import numpy as np
from interfaces import Proposer, Repair
from scenarios.generators import MONEY_COLS, SWAP_PAIRS


def _wrong(repair: Repair, rng, instance) -> Repair:
    t, prm = repair.template, dict(repair.params)
    if t == "unit_scale":
        prm["factor"] = prm["factor"] * float(rng.choice([10, 0.1, 2]))
    elif t == "null_normalize":
        prm["sentinel"] = [s for s in ["", -1, -999, 0] if s != prm["sentinel"]][int(rng.integers(0, 3))]
    elif t == "timezone_convert":
        prm["hours"] = prm["hours"] + int(rng.choice([-2, -1, 1, 2]))
    elif t == "code_remap":
        levels = sorted(instance.clean_df[prm["column"]].dropna().unique().tolist())
        right = {frozenset((k, v)) for k, v in prm["mapping"].items()}
        pairs = [p for p in combinations(levels, 2) if frozenset(p) not in right]
        if pairs:
            a, b = pairs[int(rng.integers(0, len(pairs)))]
            prm["mapping"] = {a: b, b: a}
        elif rng.random() < 0.5:                               # only two codes exist. Failure 1: a one-directional (collapsing) map
            a = sorted(prm["mapping"])[int(rng.integers(0, len(prm["mapping"])))]
            prm["mapping"] = {a: prm["mapping"][a]}
        else:                                                  # Failure 2: the swap is not corrected at all (frequency-preserving)
            prm["mapping"] = {}
    elif t == "column_swap":
        others = [p for p in SWAP_PAIRS if {p[0], p[1]} != {prm["col_a"], prm["col_b"]}]
        a, b, _ = others[int(rng.integers(0, len(others)))]
        prm = {"col_a": a, "col_b": b}
    elif t == "compound":
        steps = [dict(s) for s in prm["steps"]]
        k = int(rng.integers(0, len(steps)))
        w = _wrong(Repair(steps[k]["template"], steps[k]["params"]), rng, instance)
        steps[k] = {"template": w.template, "params": w.params}
        prm = {"steps": steps}
    elif t == "noop":                                          # over-reaction to a benign change
        return Repair("unit_scale", {"column": str(rng.choice(MONEY_COLS)), "factor": float(rng.choice([100, 0.01]))})
    return Repair(t, prm)


class OracleProposer(Proposer):
    def __init__(self, p: float = 0.75, seed: int = 0):
        self.p, self.seed = p, seed
        self.name = f"oracle_p{p}"

    def propose(self, instance, feedback=None) -> Repair:
        sid = int(instance.scenario_id[1:]) if instance.scenario_id[1:].isdigit() else 0
        rng = np.random.default_rng([self.seed, int(instance.params.get("seed", 0)), sid])
        if rng.random() < self.p:
            return instance.intended_repair
        return _wrong(instance.intended_repair, rng, instance)
