import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _common as C
import pandas as pd, streamlit as st
from harness.config import load_config
from invariants.joint import JointTest
from harness.templates import apply_repair
from proposers.oracle import OracleProposer
from scenarios.generators import ALL_SCENARIOS

st.title("Joint category-numeric test")
st.caption("Week 2 family 4: numeric behaviour inside each category, plus a check for recoded labels.")

NAMES = {"D1": "Unit scaling", "D2": "Null-sentinel", "D3": "Timezone", "D4": "Category renumbering",
         "D5": "Column swap", "D6": "Compound", "D7": "Benign evolution", "D8": "Contaminated history"}
sid = st.sidebar.selectbox("Scenario", ALL_SCENARIOS, index=3, format_func=lambda s: f"{s} - {NAMES[s]}")
seed = st.sidebar.number_input("Seed", 0, 10_000, 0)
inst = C.get_instance(sid, int(seed))
cfg = load_config()
jt = JointTest.fit(inst.history, cfg)

c1, c2, c3 = st.columns(3)
c1.metric("Fitted pairs", len(jt.pairs))
c2.metric("Detectability class", inst.det_class)
c3.metric("Drift variant", str(inst.params.get("variant") or inst.params.get("col_a") or "—"))

if not jt.pairs:
    st.warning("No (category, numeric) pairs passed eta² ≥ tau on this history.")
    st.stop()

rows = [{"category": cat, "numeric": num, "eta2": round(jt.eta[(cat, num)], 3),
         "levels": len(jt.hist[(cat, num)])} for cat, num in jt.pairs]
st.subheader("Monitored pairs")
st.dataframe(pd.DataFrame(rows), width="stretch")

pair_labels = [f"{c} × {n}" for c, n in jt.pairs]
choice = st.selectbox("Inspect pair", range(len(jt.pairs)), format_func=lambda i: pair_labels[i])
cat, num = jt.pairs[choice]

a, b = st.columns(2)
hist = pd.concat(inst.history)
h_means = hist.groupby(cat)[num].mean().rename("history")
d_means = inst.drifted_df.groupby(cat)[num].mean().rename("drifted")
chart = pd.concat([h_means, d_means], axis=1).dropna(how="all")
a.markdown(f"**Mean {num} by {cat}**")
a.bar_chart(chart)

find_d = jt.check(inst.drifted_df)
find_c = jt.check(inst.clean_df)
b.markdown("**Findings on drifted batch**")
if find_d:
    b.dataframe(pd.DataFrame([{"kind": f.kind, "level": f.level, "effect": round(f.effect, 3),
                               "message": f.message} for f in find_d]), width="stretch")
else:
    b.info("No joint finding on the drifted batch (this scenario may be invisible to the joint test).")
if find_c:
    st.error("False alarm: joint test fired on the CLEAN batch.")
else:
    st.success("Clean batch: no joint findings.")

st.subheader("After a proposed repair")
which = st.radio("Repair", ["Correct repair", "Wrong repair (oracle)"], horizontal=True)
rep = OracleProposer(1.0 if which.startswith("Correct") else 0.0, 0).propose(inst)
st.code(f"{rep.template}  {rep.params}")
try:
    out = apply_repair(inst.drifted_df, rep)
    found = jt.check(out)
    if found:
        st.error("Joint test still rejects the repaired batch")
        st.dataframe(pd.DataFrame([{"kind": f.kind, "category": f.cat, "numeric": f.num,
                                    "effect": round(f.effect, 3), "message": f.message} for f in found]), width="stretch")
    else:
        st.success("Joint pairs hold after this repair")
except Exception as e:
    st.error(f"Repair failed: {e}")
