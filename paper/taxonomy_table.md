# Detectability taxonomy (Section 4 table) - PREDICTIONS to confirm against results.csv in Week 4 (Table 3)

Classes (provisional, align with the proposal): A = visible to column-level checks; B = needs cross-column relations;
C = needs the joint category-numeric test; D = invisible to history-based checks; N = benign.

| Scenario | Variant | Class | Why | Predicted: marginal gates (B2-B4) | Predicted: SemDriftGuard |
|---|---|---|---|---|---|
| D1 | unit scaling | A | column values change scale | detect | detect |
| D2 | null sentinel | A | dtype / null profile / range change | partly (depends on dtype) | detect |
| D3 | timezone shift | D | pickup<dropoff ordering and ranges preserved; hour-of-day shift has no history invariant | miss | miss (observed 0/20 on real data) |
| D4 | informative codes (1<->2) | C | frequencies similar, tip-given-payment changes | miss | detect (joint test) |
| D4 | uninformative codes (3<->4) | D | both levels have identical numeric behaviour | miss | miss |
| D5 | fare<->total, pickup<->dropoff | B | ordering / arithmetic broken | partly | detect |
| D5 | tip<->tolls | B | rank-correlation structure changes (confirm) | partly | detect (confirm) |
| D5 | PULocationID<->DOLocationID | D | same type, similar marginals, no mined relation | miss | miss |
| D6 | compound | A | at least one component visible; dropping a D3 step is invisible | partly | partly |
| D7 | benign slice | N | legitimate change of mix | false positives expected (B2, B4) | accept |
| D8 | contaminated history | D | baseline already drifted; stability check removes unstable rules | weak | weaker, but no false rejections (observed on synthetic data) |

Key sentence for the paper: *a pure label permutation with no numeric correlate (class D) cannot be detected from history,
because no statistic of the history distinguishes the two labellings.* At least two team members must be able to explain this.
