import copy, json, shutil
import numpy as np, pandas as pd, pytest
from interfaces import Repair
from harness.config import load_config, ROOT
from harness.templates import apply_repair, inverse_repair
from harness.evaluate import frames_equal
from harness.feedback import format_counterexample, generic_feedback
from harness.runner import evaluate_repair
from scenarios.synthetic import make_synthetic_taxi
from scenarios.generators import ALL_SCENARIOS, build_instance, validate_instance
from invariants.cache import get_models
from invariants.joint import JointTest
from invariants.miner import violations
from gates import make_gates, all_gates
from gates.metamorphic import run_metamorphic
from proposers.oracle import OracleProposer
from proposers.llm import OllamaProposer, validate_repair_json
from proposers.evidence import describe_drift

CFG = load_config()


@pytest.fixture(scope="module")
def base():
    return make_synthetic_taxi(20000, 1)


def inst(base, sid, seed=0):
    return build_instance(sid, base, seed, 2000, 4)


@pytest.mark.parametrize("sid", ALL_SCENARIOS)
@pytest.mark.parametrize("seed", range(6))
def test_ground_truth_all_scenarios(base, sid, seed):
    assert validate_instance(inst(base, sid, seed))


def test_d7_is_benign_and_d8_contaminated(base):
    d7 = inst(base, "D7"); assert frames_equal(d7.clean_df, d7.drifted_df) and d7.intended_repair.template == "noop"
    d8 = inst(base, "D8"); col = d8.params["column"]
    assert d8.history[-1][col].mean() > 50 * d8.history[0][col].mean()          # later history batches carry the drift


@pytest.mark.parametrize("sid", ALL_SCENARIOS)
def test_oracle_wrong_is_truly_wrong_and_right_is_right(base, sid):
    for seed in range(8):
        i = inst(base, sid, seed)
        assert frames_equal(apply_repair(i.drifted_df, OracleProposer(1.0, 0).propose(i)), i.clean_df)
        assert not frames_equal(apply_repair(i.drifted_df, OracleProposer(0.0, 0).propose(i)), i.clean_df)


def test_oracle_probability(base):
    i = inst(base, "D1"); n = 0
    for s in range(300):
        i.params["seed"] = s; n += OracleProposer(0.75, 0).propose(i) != i.intended_repair
    assert 40 <= n <= 110


def test_inverse_repairs(base):
    df = base.head(200)
    for r in [Repair("unit_scale", {"column": "fare_amount", "factor": 100}), Repair("timezone_convert", {"columns": ["tpep_pickup_datetime"], "hours": 3}),
              Repair("column_swap", {"col_a": "fare_amount", "col_b": "tip_amount"}), Repair("code_remap", {"column": "payment_type", "mapping": {1: 2, 2: 1}})]:
        assert frames_equal(apply_repair(apply_repair(df, r), inverse_repair(r)), df)
    assert inverse_repair(Repair("null_normalize", {"column": "x", "sentinel": ""})) is None


def test_metamorphic_passes_on_good_and_catches_broken(base):
    df = base.head(300)
    assert run_metamorphic(Repair("unit_scale", {"column": "fare_amount", "factor": 2}), df) == []
    assert run_metamorphic(Repair("nonexistent", {}), df)[0]["relation"] == "executes"
    assert run_metamorphic(Repair("unit_scale", {"column": "no_such_col", "factor": 2}), df)


def test_joint_test_detects_informative_recoding_only(base):
    hit = {"informative": 0, "uninformative": 0, "balanced": 0}; tot = {"informative": 0, "uninformative": 0, "balanced": 0}
    for seed in range(30):
        i = inst(base, "D4", seed); v = i.params["variant"]; tot[v] += 1
        _, jt = get_models(i.history); f = jt.check(i.drifted_df); hit[v] += bool(f)
        if v in ("informative", "balanced"):
            assert f[0].kind == "relabel" and f[0].mapping == {1: 2, 2: 1}       # it even suggests the repair
    assert tot["informative"] and hit["informative"] == tot["informative"]
    assert tot["balanced"] and hit["balanced"] == tot["balanced"]
    assert hit["uninformative"] == 0                                              # class D: invisible to history-based checks


def test_joint_test_no_false_alarms_on_clean_and_benign(base):
    for seed in range(10):
        i = inst(base, "D1", seed); _, jt = get_models(i.history)
        assert jt.check(i.clean_df) == []
        b = inst(base, "D7", seed); _, jt = get_models(b.history); assert jt.check(b.clean_df) == []


def test_miner_new_families_and_no_false_alarms(base):
    i = inst(base, "D1", 0); invs, _ = get_models(i.history)
    fams = {x.family for x in invs}
    assert {"range", "ordering", "arithmetic", "rankcorr"} <= fams
    for seed in range(8):
        c = inst(base, "D1", seed); invs, _ = get_models(c.history)
        assert violations(invs, c.clean_df) == []


def test_rank_corr_not_poisoned_by_contaminated_history(base):
    i = inst(base, "D8", 1); invs, jt = get_models(i.history)
    for r in invs:
        if r.family == "rankcorr":
            assert abs(r.rho) > 0.4 and r.rho > 0 or r.rho < 0                    # estimated per batch, not pooled across regimes
    assert violations(invs, i.clean_df) == [] and jt.check(i.clean_df) == []


def test_semguard_never_rejects_correct_repairs_except_by_escalating_on_contaminated_history(base):
    g = make_gates(["SemGuard"]); good = OracleProposer(1.0, 0)
    for sid in ALL_SCENARIOS:
        for seed in range(5):
            i = inst(base, sid, seed)
            action = evaluate_repair(i, good.propose(i), g)[0]["action"]
            assert action == ("escalate" if sid == "D8" else "accept"), (sid, seed, action)   # D8: history-health escalation


def test_semguard_catches_what_marginals_miss(base):
    gates = {g.name: g for g in all_gates()}
    seen = 0
    for seed in range(20):
        i = inst(base, "D4", seed)
        if i.params["variant"] != "informative":
            continue
        wrong = Repair("code_remap", {"column": "payment_type", "mapping": {}})       # leaves the recoded column untouched
        assert gates["SemGuard"].decide(wrong, i.drifted_df, i.history).action == "reject"
        assert gates["B3"].decide(wrong, i.drifted_df, i.history).action == "accept"   # domain/range checks cannot see it
        assert gates["B5"].decide(wrong, i.drifted_df, i.history).action == "accept"
        seen += 1
    assert seen > 0


def test_benign_time_slice_is_flagged_only_when_marginals_look_at_timestamps(base):
    old = copy.deepcopy(CFG); old["b2"]["skip_datetime"] = old["b4"]["skip_datetime"] = False       # Week 2 behaviour
    noop = Repair("noop", {})
    for seed in range(5):
        i = inst(base, "D7", seed)
        assert make_gates(["SemGuard"])[0].decide(noop, i.drifted_df, i.history).action == "accept"
        d_old = make_gates(["B2"], old)[0].decide(noop, i.drifted_df, i.history)
        assert d_old.action != "accept" and "tpep" in d_old.reason                                     # blocked because timestamps look shifted
        for name in ["B2", "B4"]:                                                                      # default: never cites a timestamp column
            d = make_gates([name], CFG)[0].decide(noop, i.drifted_df, i.history)
            assert "tpep" not in d.reason, (name, seed, d.reason)
        assert make_gates(["B2"], CFG)[0].decide(noop, i.drifted_df, i.history).action == "accept"


def test_gates_catch_basic_wrong_repairs(base):
    gates = {g.name: g for g in all_gates()}
    i = inst(base, "D1", 2); r = i.intended_repair
    wrong = Repair("unit_scale", {**r.params, "factor": r.params["factor"] * 10})
    for n in ["B2", "B3", "B4", "SemGuard"]:
        assert gates[n].decide(wrong, i.drifted_df, i.history).action == "reject", n
    for n in ["B0", "B5"]:
        assert gates[n].decide(wrong, i.drifted_df, i.history).action == "accept", n


def test_counterexample_has_rows_and_formats(base):
    i = inst(base, "D1", 2); r = i.intended_repair
    wrong = Repair("unit_scale", {**r.params, "factor": r.params["factor"] * 10})
    d = make_gates(["SemGuard"])[0].decide(wrong, i.drifted_df, i.history)
    assert d.counterexample["rows"] and "invariant" in d.counterexample
    txt = format_counterexample(d.counterexample)
    assert "violates a rule" in txt and generic_feedback() != txt


def test_run_grid_smoke(base):
    from harness.grid import run_grid
    df = run_grid(["D1", "D4", "D7", "D5"], 2, "dev", ["B0", "B2", "B3", "SemGuard"], ps=[0.5, 0.9], workers=1, progress=False)
    assert len(df) == 4 * 2 * 2 * 4 and {"gate", "action", "repair_correct", "scenario", "det_class", "proposer"} <= set(df.columns)


def test_llm_wrapper_cache_validation_and_evidence(base):
    cfg = json.loads(json.dumps(CFG)); cfg["llm"]["cache_dir"] = "cache/test_llm"
    i = inst(base, "D1", 3); calls = []
    def fake(prompt):
        calls.append(prompt); return json.dumps({"template": i.intended_repair.template, "params": i.intended_repair.params}), 1.0
    try:
        p = OllamaProposer(cfg, client=fake, model="fake")
        assert p.propose(i) == i.intended_repair and p.propose(i) == i.intended_repair
        assert len(calls) == 1 and p.last_cached                                   # second call served from disk
        assert OllamaProposer(cfg, client=lambda x: ("not json", 0), model="bad").propose(i).template == "invalid"
    finally:
        shutil.rmtree(ROOT / "cache" / "test_llm", ignore_errors=True)
    with pytest.raises(ValueError):
        validate_repair_json({"template": "unit_scale", "params": {"column": "nope", "factor": 2}}, {"a"})
    ev = describe_drift(i, CFG); assert i.params["column"] in ev and "factor" not in ev   # evidence shows symptoms, not the answer


@pytest.mark.parametrize("page", ["app/Home.py", "app/pages/1_Scenario_Explorer.py", "app/pages/2_Gate_Comparison.py"])
def test_streamlit_pages_run(page):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / page), default_timeout=180).run()
    assert not at.exception


def test_frequency_preserving_recoding_evades_marginals_but_not_the_joint_test(base):
    gates = {g.name: g for g in make_gates(["B2", "B3", "B4", "B5", "SemGuard"])}
    noop = Repair("noop", {}); n = 0
    for seed in range(40):
        i = inst(base, "D4", seed)
        if i.params["variant"] != "balanced":
            continue
        n += 1
        f = i.clean_df["trip_class"].value_counts(normalize=True); g = i.drifted_df["trip_class"].value_counts(normalize=True)
        assert abs(f[1] - g[1]) < 0.10                                           # frequencies (almost) unchanged
        for name in ["B2", "B3", "B4", "B5"]:
            assert gates[name].decide(noop, i.drifted_df, i.history).action == "accept", name
        assert gates["SemGuard"].decide(noop, i.drifted_df, i.history).action == "reject"
    assert n > 0


# ---------------------------------------------------------------- regression tests for bugs found on real data

def test_frames_equal_ignores_datetime_resolution():
    a = pd.DataFrame({"t": pd.to_datetime(["2024-01-01 10:00", "2024-01-02 11:30", None]).astype("datetime64[us]")})
    b = pd.DataFrame({"t": a["t"].astype("datetime64[ns]")})
    assert frames_equal(a, b)
    assert not frames_equal(a, pd.DataFrame({"t": a["t"] + pd.Timedelta(hours=1)}))


def _near_constant_base(base):
    r = np.random.default_rng(5); b = base.copy()                              # rare values, like real improvement_surcharge / mta_tax
    b["improvement_surcharge"] = np.where(r.random(len(b)) < 0.0008, r.choice([0.3, 0.0, -1.0], len(b)), 1.0)
    b["mta_tax"] = np.where(r.random(len(b)) < 0.002, 0.0, 0.5)
    return b


def test_baselines_do_not_reject_correct_repairs_on_near_constant_columns(base):
    b = _near_constant_base(base); gates = make_gates(["B2", "B3", "B4", "SemGuard"]); good = OracleProposer(1.0, 0)
    for sid in ["D1", "D2", "D3", "D4", "D5", "D6"]:
        for seed in range(6):
            i = build_instance(sid, b, seed, 2000, 4)
            for g in gates:
                assert g.decide(good.propose(i), i.drifted_df, i.history).action == "accept", (g.name, sid, seed)


def test_b1_null_rate_tolerance_is_not_noisy(base):
    b = base.copy(); b.loc[np.random.default_rng(3).random(len(b)) < 0.041, "passenger_count"] = np.nan   # 4.1% nulls like real data
    g = make_gates(["B1"])[0]; good = OracleProposer(1.0, 0)
    for sid in ["D1", "D3", "D4", "D5"]:
        for seed in range(12):
            i = build_instance(sid, b, seed, 2000, 4)
            assert g.decide(good.propose(i), i.drifted_df, i.history).action == "accept", (sid, seed)


def test_scale_invariant_catches_rescaling_that_rank_checks_cannot_see(base):
    sg = make_gates(["SemGuard"])[0]
    i = inst(base, "D1", 2)
    for col in ["trip_distance", "fare_amount", "tip_amount"]:
        drifted = i.clean_df.copy(); drifted[col] = i.clean_df[col] * 100          # start from the CLEAN batch: only `col` is drifted
        for mult in (2, 10, 0.1):
            wrong = Repair("unit_scale", {"column": col, "factor": 0.01 * mult})
            assert sg.decide(wrong, drifted, i.history).action == "reject", (col, mult)
        assert sg.decide(Repair("unit_scale", {"column": col, "factor": 0.01}), drifted, i.history).action == "accept", col
    invs, _ = get_models(i.history)
    assert any(x.family == "scale" for x in invs)


def test_oracle_two_code_column_produces_both_failure_modes(base):
    kinds = set()
    for seed in range(60):
        i = inst(base, "D4", seed)
        if i.params["variant"] == "balanced":
            m = OracleProposer(0.0, 0).propose(i).params["mapping"]
            kinds.add("uncorrected" if m == {} else "collapse")
    assert kinds == {"uncorrected", "collapse"}


def test_safe_task_survives_a_failing_gate_name():
    from harness.grid import run_grid
    with pytest.raises(RuntimeError, match="every task failed"):
        run_grid(["D1"], 1, "dev", ["NOT_A_GATE"], ps=[0.5], workers=1, progress=False)
