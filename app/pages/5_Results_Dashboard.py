import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _common as C  # noqa: F401  path setup
import pandas as pd, streamlit as st
from harness.config import ROOT
from harness.metrics import summarize, scr, fpr

st.title("Results dashboard")
st.caption("Week 2 gate: SCR and FPR from `python scripts/run_grid.py` → results/results.csv.")

f = ROOT / "results" / "results.csv"
if not f.exists():
    st.info("No results yet. From the repo root run:\n\n`python scripts/run_grid.py --n 5 --workers 4`")
    st.stop()

df = pd.read_csv(f)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", len(df))
c2.metric("Scenarios", df.scenario.nunique())
c3.metric("Gates", df.gate.nunique())
c4.metric("Proposers", df.proposer.nunique() if "proposer" in df.columns else "—")

st.subheader("Overall (lower SCR and FPR is better)")
st.dataframe(summarize(df, by=("gate",)).round(3), width="stretch")

st.subheader("By scenario")
metric = st.radio("Metric", ["SCR", "FPR"], horizontal=True)
fn = scr if metric == "SCR" else fpr
table = df.groupby(["scenario", "gate"]).apply(fn, include_groups=False).unstack("gate")
st.dataframe(table.round(2), width="stretch")

if "latency_s" in df.columns:
    st.subheader("Mean latency per decision (s)")
    st.bar_chart(df.groupby("gate").latency_s.mean())
