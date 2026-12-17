import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="About SemDriftGuard",
    page_icon="🛡️",
    layout="wide",
)

st.markdown(
    """
    <style>
    [data-testid="stSidebar"] {
        background-color: #111C2D;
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

st.markdown('<span class="sdg-badge">PROJECT OVERVIEW</span>', unsafe_allow_html=True)
st.title("About SemDriftGuard")
st.caption("Invariant-Guided Verification of LLM-Generated Repairs for Silent Semantic Drift in Data Pipelines")

# --------------------------------------------------
# ABSTRACT
# --------------------------------------------------
st.subheader("Abstract")
st.write(
    "Increasingly, LLMs are used to automatically repair schema drift in self-healing data pipelines. "
    "Recent systems such as DriftMender and DAETL report repair accuracy around 84%–92%, but the remaining "
    "errors are perilous: a repair that passes schema checks and small sample checks can silently corrupt "
    "downstream data. Classical validation based on historical overlap and marginal statistics (e.g., KS, PSI, "
    "per-column bounds) misses errors that preserve column-level distributions while breaking cross-column "
    "relationships or recoding categories without changing their frequencies. "
    "**SemDriftGuard** is a lightweight, deterministic verification-gated repair framework for schema-preserving "
    "(silent) semantic drift. It mines cross-column relational invariants from clean historical data, runs a "
    "joint category–numeric level-permutation test and gold-free metamorphic checks, and escalates unsafe or "
    "contaminated batches rather than trusting an unverified repair."
)

st.divider()

# --------------------------------------------------
# ARCHITECTURE & CONTRIBUTIONS
# --------------------------------------------------
left, right = st.columns(2)

with left:
    st.subheader("Core Architecture (Zero LLM Judge)")
    st.markdown(
        """
        1. **Mined Historical Invariants:** Automatically learned from clean history batches with a split-history stability filter:
           - *Dtype, Range, Null/Sentinel Profile*
           - *Ordering constraints* (e.g., `pickup <= dropoff`, `fare <= total`)
           - *Arithmetic identities* (L1 local search with learned violation tolerance)
           - *Approximate functional dependencies, Spearman rank correlation, and robust quantile scale*
        2. **Joint Category–Numeric Test (Class C):** Holm-corrected per-level KS + Wasserstein effect size and minimum-cost level permutation (`linear_sum_assignment`) to catch frequency-preserving code swaps.
        3. **Gold-Free Metamorphic Checks:** Locality, row-order invariance, idempotence, and inverse consistency.
        4. **History Health Check:** Detects contaminated history (D8) and escalates safely instead of trusting a poisoned baseline.
        """
    )

with right:
    st.subheader("Key Experimental Highlights (Frozen Test Split)")
    st.markdown(
        """
        - **Evaluation Scale:** 1,600 held-out test instances (200 per scenario across D1–D8), 3 oracle accuracies, 33,600 paired gate decisions on real NYC Yellow Taxi data (Jan 2024).
        - **Lowest Silent Corruption:** `WrongAccept = 0.055` and `SCR = 0.080` overall; on clean-history scenarios (D1–D7), `FPR = 0.005` and `0.000` escalation.
        - **Central Class-C Result:** On frequency-preserving `D4-balanced` (`trip_class`), SemDriftGuard blocks **72/72 (100%)** of uncorrected swaps, while marginal gates (B2, B4, B5) block **0/72 (0%)**.
        - **Contaminated History (D8):** Escalates **100%** of poisoned-history batches instead of silently accepting wrong repairs or silently rejecting correct ones.
        """
    )

st.divider()

# --------------------------------------------------
# DETECTABILITY TAXONOMY
# --------------------------------------------------
st.subheader("Detectability Taxonomy (SemDrift-Eval)")
taxonomy = pd.DataFrame(
    [
        {"Class": "A", "Scenarios": "D1 (Unit scaling), D2 (Null sentinel), D6 (Compound)", "Signal": "Visible to marginal/range/scale and relational checks"},
        {"Class": "B", "Scenarios": "D5 (Column swap: fare/total, tip/tolls, pickup/dropoff)", "Signal": "Visible to cross-column relational invariants (ordering, arithmetic, rank correlation)"},
        {"Class": "C", "Scenarios": "D4-balanced (Frequency-preserving category recoding)", "Signal": "Evades marginal gates (0/72); caught 72/72 by SemDriftGuard's joint category–numeric test"},
        {"Class": "D", "Scenarios": "D3 (Uniform timezone shift), D4-uninformative (3 ↔ 4)", "Signal": "Honest blind spot: preserves all monitored history-based statistical & relational properties"},
        {"Class": "H", "Scenarios": "D8 (Contaminated history)", "Signal": "History-health check detects regime shift in history and escalates (100%)"},
        {"Class": "N", "Scenarios": "D7 (Benign evolution — last third of month)", "Signal": "No drift (intended repair is no-op); accepted with low FPR"},
    ]
)
st.dataframe(taxonomy, use_container_width=True, hide_index=True)

st.divider()

# --------------------------------------------------
# LIMITATIONS & BASE PAPERS
# --------------------------------------------------
col_l, col_r = st.columns(2)

with col_l:
    st.subheader("Honest Limitations")
    st.markdown(
        """
        - **Class-D Blind Spots:** Uniform timezone shifts (D3) preserve `pickup <= dropoff` and all non-temporal distributions, so every history-based gate matches B0 (`SCR = 0.287`).
        - **Real-Data Arithmetic Quirk:** Real NYC taxi totals equal the sum of fee components on only ~74% of rows due to inconsistent congestion/airport fee recording; the miner therefore learns allowed violation rates from history.
        - **Small-Model Retry Limit:** On a 60-instance feedback loop with `qwen2.5-coder:3b`, deterministic gating safely blocked/escalated 40% of bad first-pass repairs, but the 3B model struggled to self-correct from structured counterexamples in a single retry (`0/60` recovered vs. `4/60` generic).
        """
    )

with col_r:
    st.subheader("Base Papers & Technology Stack")
    st.markdown(
        """
        **Primary Base Papers**
        1. **DriftMender** (Tang et al., *IEEE CAIBDA 2026*) — Direct baseline `B1` (LLM repair + schema/sandbox check).
        2. **DAETL** (Wang et al., *IEEE GAIIS 2026*) — Closest agentic ETL competitor for schema-evolving data lakes.
        3. **Auto-Validate by-History / AVH** (Tu & He, *arXiv:2306.02421*) — Direct baseline `B3` (per-column history overlap).
        4. **TraceGuard-ETL** (Tang et al., *2026*) — Closest sibling paper on lineage-aware semantic validation.

        **Tech Stack**
        - Python 3.13, Pandas, NumPy, SciPy, Statsmodels, PyArrow, DuckDB, Pytest, Ollama (`qwen2.5-coder:3b`), Streamlit.
        """
    )
