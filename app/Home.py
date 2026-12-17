import json
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent

st.set_page_config(
    page_title="SemDriftGuard | Research Platform",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle dark-card styling (theme colors come from .streamlit/config.toml)
st.markdown(
    """
    <style>
    [data-testid="stSidebar"] {
        background-color: #111C2D;
    }
    [data-testid="stMetric"] {
        background-color: #172437;
        border: 1px solid rgba(24, 184, 154, 0.22);
        border-radius: 10px;
        padding: 14px 18px;
    }
    [data-testid="stMetricLabel"] {
        color: #94A3B8;
        font-size: 0.85rem;
    }
    .sdg-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background-color: rgba(24, 184, 154, 0.16);
        color: #18B89A;
        border: 1px solid rgba(24, 184, 154, 0.4);
        margin-bottom: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Header
st.markdown('<span class="sdg-badge">INTELLIGENT DATA PIPELINE VERIFICATION</span>', unsafe_allow_html=True)
st.title("SemDriftGuard")
st.caption("Invariant-guided deterministic verification of LLM-generated repairs for silent semantic drift.")

# Load real frozen test results if available (no fabricated numbers)
test_csv = ROOT / "results" / "results_test.csv"
prov_json = ROOT / "results" / "provenance.json"

c1, c2, c3, c4, c5 = st.columns(5)

if test_csv.exists():
    df = pd.read_csv(test_csv)
    sg = df[df["gate"].isin(["SemGuard", "SemDriftGuard"])]
    n_instances = int(df[["scenario", "seed"]].drop_duplicates().shape[0]) if {"scenario", "seed"} <= set(df.columns) else 0
    wrong_accept = float(((sg["action"] == "accept") & (~sg["repair_correct"].astype(bool))).mean()) if len(sg) else 0.0
    acc = sg[sg["action"] == "accept"]
    scr_val = float((~acc["repair_correct"].astype(bool)).mean()) if len(acc) else 0.0
    esc_val = float((sg["action"] == "escalate").mean()) if len(sg) else 0.0

    c1.metric("Test Instances", f"{n_instances:,}")
    c2.metric("Gate Decisions", f"{len(df):,}")
    c3.metric("SemDriftGuard WrongAccept", f"{wrong_accept:.3f}")
    c4.metric("SemDriftGuard SCR", f"{scr_val:.3f}")
    c5.metric("Escalation Rate", f"{esc_val:.3f}")
else:
    c1.metric("Test Instances", "0")
    c2.metric("Gate Decisions", "0")
    c3.metric("SemDriftGuard WrongAccept", "—")
    c4.metric("SemDriftGuard SCR", "—")
    c5.metric("Status", "Ready")
    st.info("No frozen test results found yet. Run `python scripts/run_grid.py --split test --n 200` to populate KPIs.")

if prov_json.exists():
    try:
        prov = json.loads(prov_json.read_text(encoding="utf-8"))
        st.caption(
            f"Environment: Python {prov.get('python', '—')} | "
            f"Tag: `{prov.get('git_tags_here', '—')}` | "
            f"Recorded: {prov.get('recorded_at', '—')}"
        )
    except Exception:
        pass

st.divider()

left, right = st.columns(2)

with left:
    st.subheader("Workspace Modules")
    st.markdown(
        """
        Use the sidebar to explore the full verification workflow:
        1. **Scenario Explorer** — Inspect D1–D8 silent semantic drifts and ground-truth repairs.
        2. **Gate Comparison** — Run baselines B0–B5 and SemDriftGuard side-by-side on the same repair.
        3. **Joint Test Visualizer** — Inspect the category × numeric level-permutation test (Class C).
        4. **Counterexample Loop** — Propose → Verify → Counterexample feedback → Retry or Escalate.
        5. **Results Dashboard** — Frozen test-split tables, 95% bootstrap CIs, Class-C breakdown, and figures.
        """
    )

with right:
    st.subheader("Verification Architecture")
    st.markdown(
        """
        **Deterministic Gate (Zero LLM Judge)**
        - **Mined Invariants:** dtype, range, null/sentinel profile, ordering, arithmetic identity, approximate FD, rank correlation, and scale.
        - **Joint Category–Numeric Test:** Holm-corrected per-level KS + Wasserstein effect size and minimum-cost level permutation.
        - **Gold-Free Metamorphic Checks:** locality, order invariance, idempotence, and inverse consistency.
        - **History Health Check:** detects contaminated history (D8) and escalates safely instead of trusting a poisoned baseline.
        """
    )
