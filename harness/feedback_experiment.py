"""RQ3: does one round of counterexample feedback help, and which kind? Three arms, same proposer, same verifier, same instance:
  none      verification only (N=0): a rejected repair is escalated, never retried
  generic   N retries with "your repair failed verification"
  invariant N retries with the violated invariant, failing rows and (joint test) the suggested mapping
The first attempt is identical in all arms (for the LLM it is one cached call).
ASSUMPTION: the proposer is stateless (same instance and same feedback give the same repair), as the oracle and the cached LLM are."""
import pandas as pd
from harness.counterexample_loop import run_counterexample_loop, MODES


def evaluate_arms(instance, proposer, verifier, retries: int = 1) -> list[dict]:
    rows = []
    for mode in MODES:
        res = run_counterexample_loop(instance, proposer, verifier, max_attempts=1 + retries, feedback_mode=mode)
        first = res["attempts"][0] if res["attempts"] else {}
        last = res["attempts"][-1] if res["attempts"] else {}
        show = lambda a: f"{a.get('template')} {a.get('params')}"[:170] if a else ""
        rows.append(dict(scenario=instance.scenario_id, seed=instance.params.get("seed"), det_class=instance.det_class, feedback_mode=mode,
                         status=res["status"], n_attempts=len(res["attempts"]), first_action=first.get("action"),
                         final_correct=res["final_correct"], silent_corruption=res["silent_corruption"],
                         recovered=bool(first.get("action") == "reject" and res["status"] == "accept" and res["final_correct"]),
                         first_repair=show(first), final_repair=show(last), first_reason=str(first.get("reason", ""))[:110],
                         reason=str(res["reason"])[:140]))
    return rows


def summarize_arms(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy(); d["accepted_correct"] = (d.status == "accept") & d.final_correct.fillna(False).astype(bool)
    d["escalated"] = d.status == "escalate"; d["first_rejected"] = d.first_action == "reject"
    g = d.groupby("feedback_mode").agg(instances=("seed", "count"), accepted_correct=("accepted_correct", "mean"), silent_corruption=("silent_corruption", "mean"),
                                       escalated=("escalated", "mean"), recovered=("recovered", "mean"), first_rejected=("first_rejected", "mean"),
                                       mean_attempts=("n_attempts", "mean")).reset_index()
    return g.set_index("feedback_mode").loc[[m for m in ("none", "generic", "invariant") if m in set(d.feedback_mode)]].reset_index()