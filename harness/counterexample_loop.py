"""Bounded counterexample-guided repair loop: propose -> verify -> feedback -> retry -> accept or escalate.

feedback_mode (the three arms of RQ3):
  "none"      verification only: a rejected repair is NOT retried (the batch is escalated)        = N=0
  "generic"   retry with a generic message ("your repair failed verification")
  "invariant" retry with the violated invariant, failing rows and (joint test) the suggested mapping
max_attempts = 1 + number of retries (max_attempts=2 means N=1)."""
from harness.evaluate import frames_equal
from harness.feedback import format_counterexample, generic_feedback
from harness.templates import apply_repair

MODES = ("none", "generic", "invariant")


def _is_correct(instance, repair) -> bool | None:
    """Ground-truth check (evaluation only; the verifier never sees it)."""
    try:
        return bool(frames_equal(apply_repair(instance.drifted_df, repair), instance.clean_df))
    except Exception:
        return False


def run_counterexample_loop(instance, proposer, verifier, max_attempts=3, feedback_mode="invariant"):
    """Run bounded repair attempts and return the full attempt history.
    The result has: status ('accept' | 'escalate'), reason, attempts, final_correct (None unless accepted),
    and silent_corruption (True when an INCORRECT repair was accepted)."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    if feedback_mode not in MODES:
        raise ValueError(f"feedback_mode must be one of {MODES}")
    feedback, attempts = None, []
    for number in range(1, max_attempts + 1):
        try:
            repair = proposer.propose(instance, feedback=feedback)
        except Exception as exc:
            return {"status": "escalate", "reason": f"Proposer failed: {type(exc).__name__}: {exc}", "attempts": attempts,
                    "final_correct": None, "silent_corruption": False}
        decision = verifier.decide(repair, instance.drifted_df, instance.history)
        attempts.append({"attempt": number, "template": repair.template, "params": repair.params, "action": decision.action,
                         "reason": decision.reason, "counterexample": decision.counterexample, "feedback_sent": feedback})
        if decision.action == "accept":
            ok = _is_correct(instance, repair)
            return {"status": "accept", "reason": decision.reason, "attempts": attempts, "final_correct": ok, "silent_corruption": not ok}
        if decision.action == "escalate":
            return {"status": "escalate", "reason": decision.reason, "attempts": attempts, "final_correct": None, "silent_corruption": False}
        if feedback_mode == "none":                           # N=0: no retry
            return {"status": "escalate", "reason": "Rejected; retry disabled (feedback_mode='none'). Human review required.",
                    "attempts": attempts, "final_correct": None, "silent_corruption": False}
        feedback = generic_feedback() if feedback_mode == "generic" else format_counterexample(decision.counterexample)
    return {"status": "escalate", "reason": f"Retry limit reached ({max_attempts} attempts). Human review required.",
            "attempts": attempts, "final_correct": None, "silent_corruption": False}
