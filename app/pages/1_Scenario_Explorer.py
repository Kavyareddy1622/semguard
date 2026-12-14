import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _common as C
import numpy as np, pandas as pd, streamlit as st
from scenarios.generators import ALL_SCENARIOS, validate_instance

st.title("Scenario explorer")
st.caption("Each scenario injects one kind of silent drift and stores the exact intended repair (ground truth).")
NAMES = {"D1": "Unit scaling", "D2": "Null-sentinel change", "D3": "Timezone shift", "D4": "Category renumbering",
         "D5": "Column swap", "D6": "Compound (two drifts)", "D7": "Benign evolution (no repair needed)", "D8": "Contaminated history"}
sid = st.sidebar.selectbox("Scenario", ALL_SCENARIOS, format_func=lambda s: f"{s} - {NAMES[s]}")
seed = st.sidebar.number_input("Seed", 0, 10_000, 0)
inst = C.get_instance(sid, int(seed))

c1, c2, c3 = st.columns(3)
c1.metric("Detectability class (provisional)", inst.det_class)
c2.metric("Ground truth valid", "yes" if validate_instance(inst) else "NO")
c3.metric("History batches", len(inst.history))
st.subheader("Drift parameters"); st.json({k: v for k, v in inst.params.items()}, expanded=False)
st.subheader("Intended repair"); st.code(f"{inst.intended_repair.template}  {inst.intended_repair.params}")

changed = [c for c in inst.clean_df.columns if not inst.clean_df[c].reset_index(drop=True).equals(inst.drifted_df[c].reset_index(drop=True))]
st.subheader("Columns changed by the drift"); st.write(changed or "none (benign scenario: the correct repair is a no-op)")
a, b = st.columns(2)
a.markdown("**Clean batch (T\\*)**"); a.dataframe(inst.clean_df[changed or list(inst.clean_df.columns[:6])].head(8), width="stretch")
b.markdown("**Drifted batch (T')**"); b.dataframe(inst.drifted_df[changed or list(inst.drifted_df.columns[:6])].head(8).astype(str), width="stretch")

num = [c for c in changed if inst.clean_df[c].dtype.kind == "f"]
if num:
    col = st.selectbox("Compare distribution of", num)
    hist = pd.concat(inst.history)[col].dropna().to_numpy(float)
    drf = pd.to_numeric(inst.drifted_df[col], errors="coerce").dropna().to_numpy(float)
    edges = np.histogram_bin_edges(np.concatenate([hist, drf]), bins=30)
    df = pd.DataFrame({"history": np.histogram(hist, edges)[0] / len(hist), "drifted": np.histogram(drf, edges)[0] / max(len(drf), 1)},
                      index=np.round(edges[:-1], 2))
    st.bar_chart(df)
