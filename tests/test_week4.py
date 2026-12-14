
from harness.counterexample_loop import run_counterexample_loop
from gates.semguard import SemGuardGate
from scenarios.synthetic import make_synthetic_taxi
from scenarios.generators import build_instance
from harness.config import load_config


class SequenceProposer:
    """Returns an incorrect repair first, then the correct D1 repair."""

    def __init__(self):
        self.calls = 0
        self.feedback_received = []

    def propose(self, instance, feedback=None):
        from interfaces import Repair

        self.calls += 1
        self.feedback_received.append(feedback)

        if self.calls == 1:
            return Repair(
                "unit_scale",
                {"column": "total_amount", "factor": 10.0}
            )

        return Repair(
            "unit_scale",
            {"column": "total_amount", "factor": 0.001}
        )


def test_feedback_guides_second_attempt():
    base = make_synthetic_taxi(20000, 1)
    instance = build_instance("D1", base, 42, 2000, 4)

    proposer = SequenceProposer()
    verifier = SemGuardGate(load_config())

    result = run_counterexample_loop(
        instance, proposer, verifier, max_attempts=3
    )
    print("\nFULL LOOP RESULT:")
    print(result)
    assert result["status"] == "accept"
    assert len(result["attempts"]) == 2
    assert result["attempts"][0]["action"] == "reject"
    assert result["attempts"][1]["action"] == "accept"
    assert proposer.feedback_received[0] is None
    assert proposer.feedback_received[1] is not None

    print("\nFeedback-based retry test passed.")
    print("First attempt:", result["attempts"][0]["action"])
    print("Second attempt:", result["attempts"][1]["action"])
    print("Feedback received:", proposer.feedback_received[1])


