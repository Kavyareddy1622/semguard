import copy, subprocess, sys
import pandas as pd, pytest
from harness.config import ROOT, load_config
from harness.grid import run_grid
from invariants.cache import get_models
from gates import make_gates
from gates.semguard import SemGuardGate
from proposers.evidence import describe_drift
from scenarios.synthetic import make_synthetic_taxi
from scenarios.generators import build_instance

CFG = load_config()


@pytest.fixture(scope="module")
def base():
    return make_synthetic_taxi(20000, 1)


def test_model_cache_is_keyed_by_configuration(base):
    h = build_instance("D1", base, 0, 2000, 4).history
    tight, loose = copy.deepcopy(CFG), copy.deepcopy(CFG)
    tight["miner"]["range_slack"], loose["miner"]["range_slack"] = 0.0, 0.5
    r = lambda c: next(i for i in get_models(h, c)[0] if i.family == "range" and i.column == "fare_amount")
    assert r(loose).hi > r(tight).hi                      # a changed threshold must not reuse stale models


def test_stability_switch_and_window_are_honoured(base):
    h = build_instance("D8", base, 1, 2000, 4).history
    on, off = get_models(h, CFG, True)[0], get_models(h, CFG, False)[0]
    assert len(off) >= len(on)                            # the stability check can only remove invariants
    c = copy.deepcopy(CFG); c["miner"]["stability_train_frac"] = 0.75
    assert isinstance(get_models(h, c, True)[0], list)


def test_semguard_reads_stability_switch_from_config():
    c = copy.deepcopy(CFG); c["semguard"]["use_stability"] = False
    assert SemGuardGate(c).use_stab is False and SemGuardGate(CFG).use_stab is True
    assert SemGuardGate(CFG, use_stability=False).use_stab is False


def test_grid_is_resumable_and_has_no_duplicates(base, tmp_path):
    out = tmp_path / "g.csv"
    a = run_grid(["D1", "D4"], 2, "dev", ["B0", "SemGuard"], ps=[0.5, 0.9], workers=1, out_path=out, progress=False)
    b = run_grid(["D1", "D4"], 3, "dev", ["B0", "SemGuard"], ps=[0.5, 0.9], workers=1, out_path=out, resume=True, progress=False)
    assert len(a) == 2 * 2 * 2 * 2 and len(b) == 2 * 3 * 2 * 2
    assert not b.duplicated(["scenario", "seed", "proposer", "gate"]).any()


def test_identical_repairs_get_identical_decisions(base, tmp_path):
    df = run_grid(["D1", "D2", "D3"], 3, "dev", ["B0", "B3", "SemGuard"], ps=[0.9, 0.95], workers=1, out_path=tmp_path / "x.csv", progress=False)
    right = df[df.repair_correct]
    assert (right.groupby(["scenario", "seed", "gate"]).action.nunique() == 1).all()


def test_evidence_reports_placeholder_values_without_revealing_the_repair(base):
    for seed in range(10):
        i = build_instance("D2", base, seed, 2000, 4)
        if i.params["variant"] == "minus_one":
            ev = describe_drift(i, CFG)
            assert "-1" in ev and "never occurs in clean history" in ev and "null_normalize" not in ev and "sentinel" not in ev
            return
    pytest.fail("no minus_one variant found")


def test_ablation_variants_are_distinct_and_complete():
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_ablation
    names = [g.name for g in run_ablation.variants(CFG)]
    assert len(names) == len(set(names)) == 7 + len(run_ablation.FAMILIES) and "SemGuard (full)" in names


def test_tuner_only_references_existing_config_keys():
    sys.path.insert(0, str(ROOT / "scripts"))
    import tune_thresholds
    for gate, sec, key, vals in tune_thresholds.SPECS:
        assert key in CFG[sec], (gate, sec, key)
        assert len(vals) >= 2


def test_generator_validation_script_passes():
    r = subprocess.run([sys.executable, "scripts/validate_generators.py", "--n", "3"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-400:]


def test_tuner_checkpoint_resumes_without_repeating_work(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import tune_thresholds as t
    plan = [("B3|default", "B3", {}), ("B3|b3.max_outside=0.02", "B3", {("b3", "max_outside"): 0.02})]
    ck = tmp_path / "ck.csv"
    a = t.run_plan(plan, ["D1", "D2"], range(20, 22), CFG, 1, ck)
    n_lines = len(pd.read_csv(ck))
    b = t.run_plan(plan, ["D1", "D2"], range(20, 22), CFG, 1, ck)          # same plan: everything is skipped
    assert len(pd.read_csv(ck)) == n_lines and len(a) == len(b) == 2 * 2 * 2
    c = t.run_plan(plan, ["D1", "D2"], range(20, 23), CFG, 1, ck)          # one more seed per scenario: only the new instances run
    assert len(c) == 2 * 3 * 2 and len(pd.read_csv(ck)) == n_lines + 2 * 2


def test_quick_preset_is_a_subset_of_the_full_specs():
    sys.path.insert(0, str(ROOT / "scripts"))
    import tune_thresholds as t
    full = {(s[1], s[2]) for s in t.SPECS}
    assert t.QUICK <= full and len(t.QUICK) < len(full)


def test_csv_append_survives_a_temporary_windows_file_lock(tmp_path, monkeypatch):
    from harness import safeio
    calls = {"n": 0}; real = pd.DataFrame.to_csv
    def flaky(self, *a, **k):
        calls["n"] += 1
        if calls["n"] <= 3:
            raise PermissionError("[Errno 13] Permission denied")          # what antivirus scanning does on Windows
        return real(self, *a, **k)
    monkeypatch.setattr(pd.DataFrame, "to_csv", flaky); monkeypatch.setattr(safeio.time, "sleep", lambda s: None)
    f = tmp_path / "x.csv"
    assert safeio.append_csv_safe(pd.DataFrame({"a": [1, 2]}), f) is True and calls["n"] == 4
    assert safeio.append_csv_safe(pd.DataFrame({"a": [3]}), f) is True
    assert list(safeio.read_csv_safe(f).a) == [1, 2, 3]
    calls["n"] = -10**6                                                       # a lock that never clears must not raise
    assert safeio.append_csv_safe(pd.DataFrame({"a": [9]}), tmp_path / "y.csv", tries=3) is False
