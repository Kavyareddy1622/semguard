import streamlit as st

st.set_page_config(page_title="SemGuard", layout="wide")
st.title("SemGuard")
st.write("Invariant-guided verification of LLM-generated repairs for silent semantic drift.")
st.info("Week 2: invariant miner (six families) and drift detector. Use the sidebar pages.")
st.markdown("""
**This week**
- Scenario explorer — D1–D8 drifts with ground-truth repairs
- Gate comparison — B0–B5 and SemGuard on one proposal
- Joint test visualizer — category × numeric detector (family 4)
- Results dashboard — SCR / FPR after `python scripts/run_grid.py`

**Paper families**
1. Ordering and range
2. Arithmetic identity
3. Functional dependency
4. Joint category-numeric
5. Cross-column correlation
6. Null / sentinel profile
""")
