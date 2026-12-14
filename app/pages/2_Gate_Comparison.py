import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _common as C
import pandas as pd, streamlit as st
from harness.config import ROOT
from harness.metrics import summarize
from harness.runner import evaluate_repair
from proposers.oracle import OracleProposer
from scenarios.generators import ALL_SCENARIOS

st.title("Gate comparison")
sid = st.sidebar.selectbox("Scenario", ALL_SCENARIOS)
seed = st.sidebar.number_input("Seed", 0, 10_000, 0)
which = st.sidebar.radio("Repair proposed", ["Correct repair", "Wrong repair (oracle)"])
inst = C.get_instance(sid, int(seed))
rep = OracleProposer(1.0 if which == "Correct repair" else 0.0, 0).propose(inst)
st.code(f"{rep.template}  {rep.params}")
with st.spinner("Running all gates on the same repair..."):
    rows = pd.DataFrame(evaluate_repair(inst, rep, C.get_gates()))
st.metric("Repair actually correct?", "yes" if rows.repair_correct.iloc[0] else "no")
st.dataframe(rows[["gate", "action", "reason", "latency_s"]].assign(latency_s=lambda d: d.latency_s.round(3)), width="stretch")
bad = rows[(rows.action == "accept") & (~rows.repair_correct)]
if len(bad):
    st.error("Silent corruption by: " + ", ".join(bad.gate))

st.divider(); st.subheader("Aggregate results (results/results.csv)")
f = ROOT / "results" / "results.csv"
if f.exists():
    res = pd.read_csv(f); st.dataframe(summarize(res, by=("gate",)).round(3), width="stretch")
else:
    st.info("Run `python scripts/run_grid.py` to produce results.csv.")
