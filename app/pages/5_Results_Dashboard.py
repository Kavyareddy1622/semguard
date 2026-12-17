import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _common as C  # noqa: F401
import pandas as pd
import streamlit as st

from harness.config import ROOT
from harness.metrics import summarize, scr, fpr

DISPLAY_NAME = {"SemGuard": "SemDriftGuard"}

st.set_page_config(page_title="SemDriftGuard Results", layout="wide")
st.title("SemDriftGuard Results Dashboard")
st.caption("Frozen Test Split (1,600 instances) & Development Comparisons")

results_dir = ROOT / "results"
tables_dir = results_dir / "tables"
figures_dir = results_dir / "figures"

# --------------------------------------------------
# AVAILABLE DATASETS (default: frozen test split)
# --------------------------------------------------
datasets = {
    "Week 4 – Frozen Test Split (results_test.csv)": results_dir / "results_test.csv",
    "Week 3 – Dev Merged (week3_dev_merged.csv)": results_dir / "week3_dev_merged.csv",
    "Week 2 – Dev Grid (results.csv)": results_dir / "results.csv",
    "Dev – Local LLM First 20 (llm_first20.csv)": results_dir / "llm_first20.csv",
}

available = {label: path for label, path in datasets.items() if path.exists()}

if not available:
    st.error("No evaluation CSV files found in results/. Run `python scripts/run_grid.py --split test --n 200` first.")
    st.stop()

selected = st.sidebar.selectbox("Select evaluation results", list(available.keys()), index=0)
file_path = available[selected]

@st.cache_data(show_spinner=False)
def load_csv(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)

def rename_gate_display(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for col in out.columns:
        if out[col].dtype == object or str(out[col].dtype) == "string":
            out[col] = out[col].str.replace("SemGuard", "SemDriftGuard", regex=False)
    return out

df = load_csv(str(file_path))
if "gate" in df.columns:
    df["gate"] = df["gate"].replace(DISPLAY_NAME)

st.success(f"Loaded `{file_path.name}` ({len(df):,} rows)")

# Optional scenario filter (handy for showing D1-D7 without D8)
all_scenarios = sorted(df["scenario"].unique())
exclude_d8 = st.sidebar.checkbox("Exclude D8 (contaminated history)", value=False)
view_df = df[df["scenario"] != "D8"] if exclude_d8 and "D8" in all_scenarios else df

# --------------------------------------------------
# SUMMARY METRICS
# --------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Decision Rows", f"{len(view_df):,}")
c2.metric("Scenarios", view_df["scenario"].nunique())
c3.metric("Gates", view_df["gate"].nunique())
c4.metric("Proposers", view_df["proposer"].nunique() if "proposer" in view_df.columns else "N/A")

# --------------------------------------------------
# OVERALL GATE COMPARISON
# --------------------------------------------------
st.subheader("Overall Gate Comparison")
st.caption("Lower WrongAccept, SCR, CorrectBlocked, and FPR are better.")
overall = summarize(view_df, by=("gate",))
st.dataframe(overall.round(3), use_container_width=True)

# --------------------------------------------------
# SCENARIO-WISE PERFORMANCE
# --------------------------------------------------
st.subheader("Scenario-wise Performance")
metric = st.selectbox("Choose metric", ["WrongAccept", "CorrectBlocked", "SCR", "FPR", "Escalation"])

if metric in ("SCR", "FPR"):
    fn = scr if metric == "SCR" else fpr
    table = view_df.groupby(["scenario", "gate"]).apply(fn, include_groups=False).unstack("gate")
else:
    if metric == "WrongAccept":
        vals = (view_df["action"] == "accept") & (~view_df["repair_correct"].astype(bool))
    elif metric == "CorrectBlocked":
        vals = view_df["action"].isin(["reject", "escalate"]) & view_df["repair_correct"].astype(bool)
    else:
        vals = view_df["action"] == "escalate"
    table = view_df.assign(val=vals.astype(float)).pivot_table(
        index="scenario", columns="gate", values="val", aggfunc="mean"
    )

st.dataframe(table.round(3), use_container_width=True)
st.bar_chart(table)

# --------------------------------------------------
# WEEK 4 BOOTSTRAP TABLES, CLASS C & FIGURES
# --------------------------------------------------
if file_path.name == "results_test.csv":
    st.divider()
    st.subheader("Week 4 Statistical Tables & Class-C Breakdown")

    tab1, tab2, tab3, tab4 = st.tabs(["Table 1 (95% CI)", "Table 2 (Paired Tests)", "Class C Breakdown", "Figures"])

    with tab1:
        t1 = (results_dir / "tables_no_d8" / "table1_overall.csv") if exclude_d8 else (tables_dir / "table1_overall.csv")
        if t1.exists():
            st.dataframe(rename_gate_display(load_csv(str(t1))), use_container_width=True)
        else:
            st.info("Run `python scripts/analyze_results.py` to generate Table 1.")

    with tab2:
        t2 = (results_dir / "tables_no_d8" / "table2_paired.csv") if exclude_d8 else (tables_dir / "table2_paired.csv")
        if t2.exists():
            st.dataframe(rename_gate_display(load_csv(str(t2))), use_container_width=True)
        else:
            st.info("Run `python scripts/analyze_results.py` to generate Table 2.")

    with tab3:
        cc = results_dir / "class_c_breakdown.csv"
        if cc.exists():
            st.caption("Frequency-preserving D4-balanced (trip_class, 72 test instances): SemDriftGuard blocks 72/72 uncorrected swaps; marginal gates block 0/72.")
            st.dataframe(rename_gate_display(load_csv(str(cc))), use_container_width=True)
        else:
            st.info("Run `python scripts/class_c_breakdown.py` to generate Class-C breakdown.")

    with tab4:
        figs = [
            ("Ablation Study (Figure 1)", figures_dir / "fig1_ablation.png"),
            ("Proposer Strength (Figure 2a)", figures_dir / "fig2a_proposer_strength.png"),
            ("Counterexample Feedback Loop (Figure 2b)", figures_dir / "fig2b_feedback.png"),
        ]
        for title, p in figs:
            if p.exists():
                st.markdown(f"**{title}**")
                st.image(str(p), use_container_width=True)

# --------------------------------------------------
# LATENCY COMPARISON
# --------------------------------------------------
if "latency_s" in view_df.columns:
    st.divider()
    st.subheader("Median Latency per Decision (seconds)")
    st.bar_chart(view_df.groupby("gate")["latency_s"].median())

st.divider()
st.caption(f"Viewing: {selected} | Rows shown: {len(view_df):,}")
