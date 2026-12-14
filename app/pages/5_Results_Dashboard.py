
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _common as C  # noqa: F401
import pandas as pd
import streamlit as st

from harness.config import ROOT
from harness.metrics import summarize, scr, fpr


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="SemGuard Results",
    layout="wide"
)

st.title("SemGuard Results Dashboard")
st.caption("Experimental Evaluation – Week 2 and Week 3")

results_dir = ROOT / "results"


# --------------------------------------------------
# AVAILABLE FINAL DATASETS
# --------------------------------------------------

datasets = {
    "Week 3 – Final (History Health)": "week3_dev_historyhealth.csv",
    "Week 2 – Baseline": "week2_baseline.csv",
}

available = {
    label: results_dir / filename
    for label, filename in datasets.items()
    if (results_dir / filename).exists()
}

if not available:
    st.error("No evaluation CSV files found in the results folder.")
    st.stop()


# --------------------------------------------------
# DATASET SELECTION
# --------------------------------------------------

selected = st.selectbox(
    "Select evaluation results",
    list(available.keys()),
    index=0
)

file_path = available[selected]
df = pd.read_csv(file_path)

st.success(f"Loaded: {file_path.name}")


# --------------------------------------------------
# SUMMARY METRICS
# --------------------------------------------------

c1, c2, c3, c4 = st.columns(4)

c1.metric("Evaluation Rows", len(df))
c2.metric("Scenarios", df["scenario"].nunique())
c3.metric("Gates", df["gate"].nunique())

c4.metric(
    "Proposers",
    df["proposer"].nunique()
    if "proposer" in df.columns
    else "N/A"
)


# --------------------------------------------------
# OVERALL GATE COMPARISON
# --------------------------------------------------

st.subheader("Overall Gate Comparison")
st.caption("Lower SCR and FPR are better.")

overall = summarize(df, by=("gate",))

st.dataframe(
    overall.round(3),
    use_container_width=True
)


# --------------------------------------------------
# SCENARIO-WISE PERFORMANCE
# --------------------------------------------------

st.subheader("Scenario-wise Performance")

metric = st.selectbox(
    "Choose metric",
    [
        "SCR",
        "FPR",
        "WrongAccept",
        "CorrectBlocked",
        "Escalation"
    ]
)

if metric in ["SCR", "FPR"]:

    fn = scr if metric == "SCR" else fpr

    table = (
        df.groupby(["scenario", "gate"])
        .apply(fn, include_groups=False)
        .unstack("gate")
    )

else:

    if metric == "WrongAccept":

        values = (
            (df["action"] == "accept")
            & (~df["repair_correct"].astype(bool))
        )

    elif metric == "CorrectBlocked":

        values = (
            df["action"].isin(["reject", "escalate"])
            & df["repair_correct"].astype(bool)
        )

    else:

        values = df["action"] == "escalate"

    temp = df.assign(
        metric_value=values.astype(float)
    )

    table = temp.pivot_table(
        index="scenario",
        columns="gate",
        values="metric_value",
        aggfunc="mean"
    )


st.dataframe(
    table.round(3),
    use_container_width=True
)

st.subheader(f"{metric} Comparison")

st.bar_chart(table)


# --------------------------------------------------
# WEEK 3 DETAILED SCENARIO RESULTS
# Show ONLY when Week 3 is selected
# --------------------------------------------------

if selected == "Week 3 – Final (History Health)":

    st.divider()

    st.subheader("Week 3 – Complete D1 to D8 Results")

    summary_file = (
        results_dir / "week3_scenario_summary.csv"
    )

    if summary_file.exists():

        scenario_df = pd.read_csv(summary_file)

        st.dataframe(
            scenario_df.round(3),
            use_container_width=True
        )

        st.download_button(
            label="Download Week 3 Scenario Summary",
            data=scenario_df.to_csv(index=False),
            file_name="week3_scenario_summary.csv",
            mime="text/csv"
        )

        # SemGuard-specific results
        st.subheader("SemGuard Final Performance")

        semguard_df = scenario_df[
            scenario_df["Gate"] == "SemGuard"
        ]

        st.dataframe(
            semguard_df.round(3),
            use_container_width=True
        )

    else:

        st.warning(
            "Week 3 scenario summary CSV was not found."
        )


# --------------------------------------------------
# LATENCY COMPARISON
# --------------------------------------------------

if "latency_s" in df.columns:

    st.divider()

    st.subheader("Mean Latency per Decision (seconds)")

    latency = df.groupby("gate")["latency_s"].mean()

    st.bar_chart(latency)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    f"Currently viewing: {selected} | "
    f"Total records: {len(df)}"
)
