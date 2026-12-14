import copy
import numpy as np, pandas as pd
import pytest
from harness.config import load_config
from gates import make_gates
from gates.semguard import SemGuardGate
from invariants.health import history_inconsistent, history_scale_report
from scenarios.synthetic import make_synthetic_taxi
from scenarios.generators import build_instance, split_batches

CFG = load_config()


@pytest.fixture(scope="module")
def base():
    return make_synthetic_taxi(20000, 1)


def test_zero_dominated_columns_are_ignored():
    # a rare fee: q90 is 0 in three batches and 1.75 in one. The ratio is undefined and must NOT trigger an escalation.
    r = np.random.default_rng(0)
    hist = [pd.DataFrame({"fee": np.where(r.random(1000) < p, 1.75, 0.0), "x": r.normal(10, 1, 1000)}) for p in (0.02, 0.03, 0.15, 0.02)]
    assert "fee" not in history_scale_report(hist)
    assert history_inconsistent(hist, 10.0)[0] is False


def test_gross_contamination_is_detected_and_clean_history_is_not(base):
    flagged_clean = flagged_dirty = 0
    for seed in range(15):
        h, _ = split_batches(base, seed, 2000, 4)
        flagged_clean += history_inconsistent(h)[0]
        flagged_dirty += history_inconsistent(build_instance("D8", base, seed, 2000, 4).history)[0]
    assert flagged_clean == 0 and flagged_dirty == 15


def test_mild_contamination_is_NOT_detected_documented_limitation(base):
    h, _ = split_batches(base, 3, 2000, 4)
    h = [x.copy() for x in h]
    for x in h[2:]:
        x["fare_amount"] = x["fare_amount"] * 3                    # a 3x scale shift in half of the history
    assert history_inconsistent(h, 10.0)[0] is False                # the check only reacts to gross (>= ~10x) contamination


def test_semguard_escalates_on_contaminated_history_and_the_switch_works(base):
    i = build_instance("D8", base, 2, 2000, 4)
    g_on, g_off = SemGuardGate(CFG), SemGuardGate(CFG, use_history_health=False)
    d = g_on.decide(i.intended_repair, i.drifted_df, i.history)
    assert d.action == "escalate" and d.counterexample["history_health"] is True
    assert g_off.decide(i.intended_repair, i.drifted_df, i.history).action != "escalate"
    c = copy.deepcopy(CFG); c["semguard"]["history_health"] = False
    assert SemGuardGate(c).use_health is False


def test_health_check_does_not_touch_other_scenarios(base):
    g = SemGuardGate(CFG)
    for sid in ["D1", "D2", "D3", "D4", "D5", "D6", "D7"]:
        i = build_instance(sid, base, 1, 2000, 4)
        assert g.decide(i.intended_repair, i.drifted_df, i.history).action == "accept", sid
