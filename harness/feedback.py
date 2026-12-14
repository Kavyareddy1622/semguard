"""Two feedback types for the counterexample loop: invariant-derived (specific) and generic."""


def generic_feedback() -> str:
    return "Your repair failed verification. Propose a different repair."


def format_counterexample(counterexample: dict | None, max_chars: int = 600) -> str:
    if not counterexample:
        return generic_feedback()
    ce = counterexample
    if ce.get("joint"):
        txt = f"Verification failed: {ce['message']}."
        if ce.get("suggested_mapping"):
            txt += f" The values of '{ce['category']}' appear permuted; batch level -> history level: {ce['suggested_mapping']}."
    elif "invariant" in ce:
        txt = f"Verification failed: the repaired data violates a rule that always held in clean history: {ce['invariant']}. {ce['message']}."
        if ce.get("rows"):
            txt += f" Example failing rows: {ce['rows'][:2]}."
    elif "metamorphic" in ce:
        txt = f"Verification failed: metamorphic relation '{ce['metamorphic']}': {ce.get('message', '')}."
    elif "column" in ce:
        txt = f"Verification failed on column '{ce['column']}': " + ", ".join(f"{k}={v}" for k, v in ce.items() if k != "column") + "."
    else:
        txt = generic_feedback()
    return txt[:max_chars] + (" Propose a corrected repair." if "Propose" not in txt else "")
