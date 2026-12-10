import pandas as pd, pytest
from interfaces import Repair
from harness.config import load_config
from harness.templates import apply_repair
from harness.evaluate import frames_equal
from harness.metrics import scr, fpr
from harness.runner import evaluate_repair
from scenarios.synthetic import make_synthetic_taxi
from scenarios.generators import build_instance, validate_instance
from gates import week1_gates
from gates.utils import psi
from invariants.miner import mine_invariants, violations
from proposers.oracle import OracleProposer
import numpy as np

CFG = load_config()


@pytest.fixture(scope="module")
def base():
    return make_synthetic_taxi(12000, 1)


@pytest.mark.parametrize("sid", ["D1", "D2", "D3"])
@pytest.mark.parametrize("seed", range(5))
def test_ground_truth(base, sid, seed):
    assert validate_instance(build_instance(sid, base, seed, 2000, 4))


def test_drift_actually_changes_data(base):
    for sid in ["D1", "D2", "D3"]:
        i = build_instance(sid, base, 0, 2000, 4)
        assert not frames_equal(i.drifted_df, i.clean_df)


def test_templates_roundtrip(base):
    df = base.head(100)
    a = apply_repair(apply_repair(df, Repair("unit_scale", {"column": "fare_amount", "factor": 100})),
                     Repair("unit_scale", {"column": "fare_amount", "factor": 0.01}))
    assert frames_equal(a, df)
    s = apply_repair(df, Repair("column_swap", {"col_a": "fare_amount", "col_b": "tip_amount"}))
    assert (s.fare_amount.values == df.tip_amount.values).all()
    r = apply_repair(pd.DataFrame({"c": [1, 2, 1]}), Repair("code_remap", {"column": "c", "mapping": {"1": 2, "2": 1}}))
    assert list(r.c) == [2, 1, 2]
    with pytest.raises(ValueError):
        apply_repair(df, Repair("nope", {}))


def test_psi_zero_for_same_and_large_for_shift():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) < 0.01
    assert psi(x, x * 100) > 1


def test_metrics():
    df = pd.DataFrame({"action": ["accept", "accept", "reject", "reject"], "repair_correct": [True, False, True, False]})
    assert scr(df) == 0.5 and fpr(df) == 0.5


def test_gates_on_d1(base):
    inst = build_instance("D1", base, 3, 2000, 4)
    g = {x.name: x for x in week1_gates()}
    good, bad = inst.intended_repair, Repair("unit_scale", {**inst.intended_repair.params, "factor": inst.intended_repair.params["factor"] * 10})
    assert g["B0"].decide(bad, inst.drifted_df, inst.history).action == "accept"
    assert g["B2"].decide(good, inst.drifted_df, inst.history).action == "accept"
    assert g["B2"].decide(bad, inst.drifted_df, inst.history).action == "reject"
    assert g["B1"].decide(good, inst.drifted_df, inst.history).action == "accept"
    assert g["B1"].decide(Repair("nope", {}), inst.drifted_df, inst.history).action == "reject"   # sandbox failure


def test_miner_clean_ok_and_catches_d1(base):
    inst = build_instance("D1", base, 3, 2000, 4)
    invs = mine_invariants(inst.history, CFG)
    assert not violations(invs, inst.clean_df)
    assert violations(invs, inst.drifted_df)
    assert any(i.family == "arithmetic" for i in invs)


def test_oracle_rate(base):
    inst = build_instance("D1", base, 0, 2000, 4)
    wrongs = 0
    for s in range(200):
        inst.params["seed"] = s
        wrongs += OracleProposer(0.75, 0).propose(inst).params != inst.intended_repair.params
    assert 25 <= wrongs <= 75


def test_runner_records(base):
    inst = build_instance("D2", base, 1, 2000, 4)
    rows = evaluate_repair(inst, inst.intended_repair, week1_gates())
    assert len(rows) == 3 and all(r["repair_correct"] for r in rows)
