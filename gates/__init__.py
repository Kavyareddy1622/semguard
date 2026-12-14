from gates.b0_accept_all import B0AcceptAll
from gates.b1_schema_sandbox import B1SchemaSandboxSample
from gates.b2_statistical import B2Statistical
from gates.b3_history_overlap import B3HistoryOverlap
from gates.b4_profile import B4Profile
from gates.b5_wellformed_meta import B5WellFormedMetamorphic
from gates.semguard import SemGuardGate

GATE_CLASSES = {"B0": B0AcceptAll, "B1": B1SchemaSandboxSample, "B2": B2Statistical, "B3": B3HistoryOverlap,
                "B4": B4Profile, "B5": B5WellFormedMetamorphic, "SemGuard": SemGuardGate}


def make_gates(names=None, cfg=None):
    names = names or list(GATE_CLASSES)
    return [GATE_CLASSES[n](cfg) if n != "B0" else GATE_CLASSES[n]() for n in names]


def week1_gates():
    return make_gates(["B0", "B1", "B2"])


def all_gates(cfg=None):
    return make_gates(None, cfg)
