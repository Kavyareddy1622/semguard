
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
import pandas as pd

import _common as C

from harness.config import load_config
from harness.counterexample_loop import run_counterexample_loop
from gates.semguard import SemGuardGate
from proposers.oracle import OracleProposer
from proposers.llm import OllamaProposer
from scenarios.generators import ALL_SCENARIOS


st.title("Counterexample-Guided Repair Loop")

st.caption(
    "Week 4: Propose → Verify → Counterexample feedback → Retry → "
    "Accept or escalate."
)

NAMES = {
    "D1": "Unit scaling",
    "D2": "Null sentinel",
    "D3": "Timezone",
    "D4": "Category renumbering",
    "D5": "Column swap",
    "D6": "Compound drift",
    "D7": "Benign evolution",
    "D8": "Contaminated history",
}

# Sidebar controls
sid = st.sidebar.selectbox(
    "Scenario",
    ALL_SCENARIOS,
    index=0,
    format_func=lambda s: f"{s} - {NAMES[s]}"
)

seed = st.sidebar.number_input(
    "Seed", min_value=0, max_value=10000, value=42
)

max_attempts = st.sidebar.slider(
    "Maximum repair attempts",
    min_value=1,
    max_value=5,
    value=3
)

proposer_choice = st.sidebar.selectbox(
    "Repair proposer",
    [
        "Ollama (Qwen2.5-Coder 3B)",
        "Oracle (correct repair baseline)"
    ]
)

st.sidebar.info(
    "Ollama uses verifier feedback to generate new proposals. "
    "Oracle supplies the known correct repair and is only a baseline."
)

# Load configuration and scenario
cfg = load_config()
instance = C.get_instance(sid, int(seed))

# Scenario information
c1, c2, c3 = st.columns(3)

c1.metric("Scenario", sid)
c2.metric("Detectability", str(instance.det_class))
c3.metric("Maximum attempts", max_attempts)

st.subheader("Drifted batch")

st.write(
    f"Rows: {len(instance.drifted_df)} | "
    f"Columns: {len(instance.drifted_df.columns)}"
)

with st.expander("View drifted data"):
    st.dataframe(instance.drifted_df.head(10), width="stretch")

st.divider()

st.subheader("Run counterexample-guided repair")

st.write(
    "SemDriftGuard independently verifies every proposed repair. "
    "Rejected proposals generate feedback for the next attempt."
)

if st.button("Run Repair Loop", type="primary", width="stretch"):

    verifier = SemGuardGate(cfg)

    if proposer_choice.startswith("Ollama"):
        proposer = OllamaProposer(cfg)
    else:
        proposer = OracleProposer(p=1.0, seed=int(seed))

    with st.spinner("Running repair and verification loop..."):
        result = run_counterexample_loop(
            instance=instance,
            proposer=proposer,
            verifier=verifier,
            max_attempts=max_attempts
        )

    st.session_state["week4_loop_result"] = result
    st.session_state["week4_proposer"] = proposer_choice

# Display results
if "week4_loop_result" in st.session_state:

    result = st.session_state["week4_loop_result"]

    st.divider()
    st.subheader("Repair loop results")

    r1, r2 = st.columns(2)

    r1.metric("Attempts performed", len(result["attempts"]))
    r2.metric("Final status", result["status"].upper())

    if result["status"] == "accept":
        st.success("Repair accepted by SemDriftGuard.")
    else:
        st.warning("Repair escalated for human review.")

    st.write("Final reason:", result["reason"])

    # Display each attempt
    st.subheader("Attempt-by-attempt verification")

    for attempt in result["attempts"]:

        number = attempt["attempt"]
        action = attempt["action"]

        with st.expander(
            f"Attempt {number} — {action.upper()}",
            expanded=True
        ):

            st.markdown("**Proposed repair**")

            st.code(
                f"Template: {attempt['template']}\n"
                f"Parameters: {attempt['params']}"
            )

            if action == "accept":
                st.success(attempt["reason"])

            elif action == "reject":
                st.error(attempt["reason"])

            else:
                st.warning(attempt["reason"])

            # Counterexample from verifier
            if attempt["counterexample"]:
                st.markdown("**Verifier counterexample**")
                st.json(attempt["counterexample"])

            # Feedback sent to next proposal
            if attempt["feedback_sent"]:
                st.markdown("**Feedback received from previous attempt**")
                st.info(attempt["feedback_sent"])
            else:
                st.caption("No previous feedback: this is the first attempt.")

    # Attempt summary
    if result["attempts"]:
        st.subheader("Attempt summary")

        summary = pd.DataFrame([
            {
                "Attempt": a["attempt"],
                "Template": a["template"],
                "Decision": a["action"],
                "Reason": a["reason"]
            }
            for a in result["attempts"]
        ])

        st.dataframe(summary, width="stretch")

    if st.session_state["week4_proposer"].startswith("Oracle"):
        st.caption(
            "Oracle baseline: uses the known correct repair. "
            "This does not demonstrate LLM feedback learning."
        )

    st.success("Counterexample loop execution completed.")
