"""B5: well-formedness (schema/dtypes/null rates after repair) + metamorphic relations. NO mined relational invariants."""
from interfaces import Gate, Decision
from harness.config import load_config
from harness.templates import apply_repair
from gates.metamorphic import run_metamorphic
from gates.utils import numeric_view


class B5WellFormedMetamorphic(Gate):
    name = "B5"

    def __init__(self, cfg=None):
        self.cfg = cfg or load_config()

    def decide(self, repair, drifted_df, history):
        try:
            out = apply_repair(drifted_df, repair)
        except Exception as e:
            return Decision("reject", f"repair failed: {e}")
        ref = history[-1]
        if list(out.columns) != list(ref.columns):
            return Decision("reject", "columns differ from history schema")
        for col in ref.columns:
            if out[col].dtype.kind != ref[col].dtype.kind:
                return Decision("reject", f"dtype of {col} differs from history", {"column": col})
            if numeric_view(out[col]).isna().mean() > numeric_view(ref[col]).isna().mean() + 0.05:
                return Decision("reject", f"repair introduced nulls in {col}", {"column": col})
        fails = run_metamorphic(repair, drifted_df)
        if fails:
            return Decision("reject", f"metamorphic relation failed: {fails[0]['relation']}", fails[0])
        return Decision("accept", "well-formed; metamorphic relations hold")
