import time
from harness.templates import apply_repair
from harness.evaluate import frames_equal


def evaluate_repair(instance, repair, gates) -> list[dict]:
    """Run EVERY gate on the same proposal; record decision + whether the repair is truly correct."""
    try:
        correct = frames_equal(apply_repair(instance.drifted_df, repair), instance.clean_df)
    except Exception:
        correct = False
    rows = []
    for g in gates:
        t0 = time.perf_counter()
        d = g.decide(repair, instance.drifted_df, instance.history)
        rows.append(dict(scenario=instance.scenario_id, gate=g.name, action=d.action, reason=d.reason,
                         repair_template=repair.template, repair_correct=correct,
                         latency_s=time.perf_counter() - t0))
    return rows
