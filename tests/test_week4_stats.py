import copy, subprocess, sys
import numpy as np, pandas as pd, pytest
from interfaces import Decision, Repair
from harness import stats
from harness.config import ROOT, load_config
from harness.counterexample_loop import run_counterexample_loop
from harness.feedback import generic_feedback
from harness.feedback_experiment import evaluate_arms, summarize_arms
from harness.grid import run_grid
from harness.metrics import summarize
from gates import make_gates
from gates.semguard import SemGuardGate
from proposers.llm import PROMPT
from scenarios.synthetic import make_synthetic_taxi
from scenarios.generators import build_instance

CFG = load_config()


def frame(rows):
    return pd.DataFrame(rows, columns=["gate", "scenario", "seed", "proposer", "action", "repair_correct", "latency_s", "det_class", "variant", "split"])


def synthetic_results(n=40, seed=0):
    r = np.random.default_rng(seed); rows = []
    for i in range(n):
        wrong = r.random() < 0.5
        for gate, leak in [("good", 0.0), ("bad", 0.8)]:
            acc = (not wrong) or (r.random() < leak)
            rows.append([gate, "D1", i, "oracle_p0.5", "accept" if acc else "reject", not wrong, 0.1, "A", "", "dev"])
    return frame(rows)


def test_instance_counts_reproduce_the_pooled_metrics():
    df = run_grid(["D1", "D4", "D8"], 2, "dev", ["B0", "B3", "SemGuard"], ps=[0.5, 0.9], workers=1, progress=False)
    c = stats.instance_counts(df); ref = summarize(df, by=("gate",)).set_index("gate")
    for g, sub in c.groupby("gate"):
        m = stats.metrics_from_sums(sub[stats.COUNT_COLS].sum().to_numpy())
        assert np.isclose(m["WrongAccept"], ref.loc[g, "WrongAccept"]) and np.isclose(m["CorrectBlocked"], ref.loc[g, "CorrectBlocked"])
        for k in ("SCR", "FPR"):
            assert (np.isnan(m[k]) and np.isnan(ref.loc[g, k])) or np.isclose(m[k], ref.loc[g, k])


def test_scr_is_undefined_not_zero_when_nothing_is_accepted():
    df = frame([["g", "D8", i, "p", "escalate", i % 2 == 0, 0.1, "D", "", "dev"] for i in range(10)])
    m = stats.metrics_from_sums(stats.instance_counts(df)[stats.COUNT_COLS].sum().to_numpy())
    assert np.isnan(m["SCR"]) and m["WrongAccept"] == 0 and m["CorrectBlocked"] == 0.5


def test_bootstrap_ci_brackets_the_estimate_and_shrinks_with_more_data():
    small, big = synthetic_results(30), synthetic_results(300)
    ts, tb = (stats.overall_table(stats.instance_counts(d), 500) for d in (small, big))
    for t in (ts, tb):
        r = t[t.gate == "bad"].iloc[0]; assert r.WrongAccept_lo <= r.WrongAccept <= r.WrongAccept_hi
    w = lambda t: (t[t.gate == "bad"].WrongAccept_hi - t[t.gate == "bad"].WrongAccept_lo).iloc[0]
    assert w(tb) < w(ts)


def test_paired_comparison_finds_a_real_difference_and_holm_never_lowers_p():
    df = synthetic_results(80); df = pd.concat([df, df[df.gate == "good"].assign(gate="same")])
    t = stats.paired_table(stats.instance_counts(df), df, ref="good", B=500)
    bad = t[t.comparison == "good - bad"].iloc[0]; same = t[t.comparison == "good - same"].iloc[0]
    assert bad.dWrongAccept < 0 and bad.dWrongAccept_hi < 0 and bad.mcnemar_p < 0.01 and bad.mcnemar_ref_only == 0
    assert same.dWrongAccept == 0 and same.mcnemar_p == 1.0
    assert (t.mcnemar_p_holm >= t.mcnemar_p - 1e-12).all() and (t.dWrongAccept_p_boot_holm >= t.dWrongAccept_p_boot - 1e-12).all()


def test_detectability_table_groups_by_class():
    df = synthetic_results(60); df.loc[df.seed % 2 == 0, "det_class"] = "D"
    t = stats.detectability_table(df, ("det_class",), B=300)
    assert set(t.det_class) == {"A", "D"} and ((t.DetectWrong >= t.lo) & (t.DetectWrong <= t.hi)).all()
    assert t[(t.gate == "good")].DetectWrong.min() == 1.0          # the good gate blocks every wrong repair


class Scripted:
    def __init__(self, repairs): self.repairs, self.i, self.feedback = repairs, 0, []
    def propose(self, instance, feedback=None):
        self.feedback.append(feedback); r = self.repairs[min(self.i, len(self.repairs) - 1)]; self.i += 1; return r


class Verifier:
    def decide(self, repair, drifted_df, history):
        return Decision("reject", "bad", {"invariant": "range[x]", "message": "x too big", "rows": []}) if repair.template == "noop" else Decision("accept", "ok")


@pytest.fixture(scope="module")
def inst():
    return build_instance("D1", make_synthetic_taxi(20000, 1), 3, 2000, 4)


def test_feedback_modes_none_generic_invariant(inst):
    wrong, right = Repair("noop", {}), inst.intended_repair
    p = Scripted([wrong, right]); r = run_counterexample_loop(inst, p, Verifier(), max_attempts=2, feedback_mode="none")
    assert r["status"] == "escalate" and len(r["attempts"]) == 1 and p.feedback == [None]            # N=0: no retry
    p = Scripted([wrong, right]); r = run_counterexample_loop(inst, p, Verifier(), max_attempts=2, feedback_mode="generic")
    assert r["status"] == "accept" and r["final_correct"] is True and p.feedback[1] == generic_feedback()
    p = Scripted([wrong, right]); r = run_counterexample_loop(inst, p, Verifier(), max_attempts=2, feedback_mode="invariant")
    assert r["status"] == "accept" and "range[x]" in p.feedback[1] and p.feedback[1] != generic_feedback()
    with pytest.raises(ValueError):
        run_counterexample_loop(inst, p, Verifier(), feedback_mode="bogus")


def test_loop_flags_silent_corruption_and_gives_up_after_the_limit(inst):
    wrong_but_accepted = Repair("unit_scale", {"column": "fare_amount", "factor": 3.0})
    r = run_counterexample_loop(inst, Scripted([wrong_but_accepted]), Verifier(), max_attempts=2)
    assert r["status"] == "accept" and r["final_correct"] is False and r["silent_corruption"] is True
    r = run_counterexample_loop(inst, Scripted([Repair("noop", {})]), Verifier(), max_attempts=3)
    assert r["status"] == "escalate" and len(r["attempts"]) == 3


class FeedbackAware:
    """Stateless, like the oracle and the cached LLM: same instance + same feedback -> same repair. Fixes the repair only when told why it failed."""
    def __init__(self, right): self.right = right
    def propose(self, instance, feedback=None): return self.right if feedback else Repair("noop", {})


class FeedbackBlind:
    def propose(self, instance, feedback=None): return Repair("noop", {})


def test_feedback_arms_only_help_when_the_proposer_can_use_feedback(inst):
    s = summarize_arms(pd.DataFrame(evaluate_arms(inst, FeedbackAware(inst.intended_repair), Verifier(), retries=1))).set_index("feedback_mode")
    assert s.loc["none", "recovered"] == 0 and s.loc["generic", "recovered"] == 1 and s.loc["invariant", "recovered"] == 1
    assert s.loc["none", "escalated"] == 1 and s.loc["invariant", "accepted_correct"] == 1
    blind = summarize_arms(pd.DataFrame(evaluate_arms(inst, FeedbackBlind(), Verifier(), retries=1))).set_index("feedback_mode")
    assert (blind.recovered == 0).all()                                                           # a proposer that ignores feedback gains nothing


def test_prompt_contains_no_benchmark_specific_literals():
    # regression: an earlier prompt contained the D6 answer (passenger_count / sentinel -1 / taxi timestamps / hours 8)
    for bad in ["passenger_count", "tpep_", "payment_type", "trip_class", "fare_amount", "total_amount", "sentinel\": -1", "\"hours\": 8"]:
        assert bad not in PROMPT, bad


def test_semguard_accepts_the_teammates_config_key_names(inst):
    c = copy.deepcopy(CFG); c["semguard"].pop("history_health", None); c["semguard"].pop("history_max_q90_ratio", None)
    c["semguard"]["use_history_health"] = False; c["semguard"]["history_scale_ratio"] = 3.0
    g = SemGuardGate(c); assert g.use_health is False and g.max_ratio == 3.0
    c["semguard"]["use_history_health"] = True; assert SemGuardGate(c).use_health is True


def test_analysis_and_figure_scripts_run_end_to_end(tmp_path):
    grid = tmp_path / "grid.csv"
    run_grid(["D1", "D4"], 3, "test", ["B0", "B3", "SemGuard"], ps=[0.5, 0.9], workers=1, out_path=grid, progress=False)
    out = tmp_path / "tables"
    r = subprocess.run([sys.executable, "scripts/analyze_results.py", "--input", str(grid), "--out", str(out), "--boot", "200"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-600:]
    assert (out / "week4_tables.md").exists() and (out / "table1_overall.csv").exists() and (out / "table3_detectability_class.csv").exists()
    r = subprocess.run([sys.executable, "scripts/make_figures.py", "--grid", str(grid), "--ablation", str(tmp_path / "none.csv"), "--feedback", str(tmp_path / "none2.csv"),
                        "--out", str(tmp_path / "fig"), "--boot", "100"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and (tmp_path / "fig" / "fig2a_proposer_strength.png").exists(), r.stderr[-600:]


@pytest.mark.parametrize("page", ["app/pages/3_Joint_Test_Visualizer.py", "app/pages/4_Counterexample_Loop.py", "app/pages/5_Results_Dashboard.py"])
def test_teammate_streamlit_pages_run(page):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / page), default_timeout=180).run()
    assert not at.exception, [e.value[:200] for e in at.exception]
