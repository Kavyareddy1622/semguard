# Detectability taxonomy (Section 4 table)

Classes (provisional; align with your proposal's taxonomy):
A = visible to column-level (marginal) checks   B = visible only to cross-column (relational) invariants
C = visible only to the joint category-numeric test   D = invisible to history-based checks   N = benign (should be accepted)

| Scenario | Variant | Class | Why | Observed so far (dev split, small n) |
|---|---|---|---|---|
| D1 | unit scaling | A | column scale changes | caught by B2, B4, SemGuard (SCR 0.00 in the dev grid); B1 and B5 miss it |
| D2 | null sentinel (empty / -1) | A | dtype, null profile or range changes | B3, B4 and SemGuard SCR 0.00; B2 0.06 |
| D3 | timezone shift | D | ordering and ranges preserved; no history rule on hour of day | every gate has the same SCR as accept-everything (0.27) - the clearest blind spot |
| D4 | payment codes 1<->2 | A | tip behaviour changes, but code frequencies also change (70% vs 24%) | marginal gates see it |
| D4 | payment codes 3<->4 (rare codes) | D | two rare codes with identical numeric behaviour | not detected by SemGuard; see note below |
| D4 | trip_class 1<->2 (balanced) | C | frequencies preserved (about 50/50), meaning reversed | an uncorrected swap passes B2, B3, B4, B5 and is blocked by SemGuard's joint test (dev grid: WrongAccept 0.14 vs 0.00) |
| D5 | fare<->total, pickup<->dropoff | B | ordering and arithmetic broken | SemGuard SCR 0.00 |
| D5 | tip<->tolls | B | rank-correlation structure changes (to confirm) | to confirm in the test split |
| D5 | PULocationID<->DOLocationID | ? | pickup and dropoff zone distributions differ on real data, so marginal checks may see it | classify empirically; may be A, not D |
| D6 | compound | A | at least one component visible; a wrong timezone step is invisible | SemGuard SCR 0.09 (residual is the D3 part) |
| D7 | benign slice (no repair needed) | N | legitimate change of mix | B2 and B4 block 100% of correct no-ops (false positives); SemGuard blocks 0% |
| D8 | contaminated history | D | baseline already drifted; the stability check removes the affected rules | marginal gates block correct repairs; SemGuard does not block, but accepts wrong ones (SCR equals accept-everything) |

Note: the D4 3<->4 "uninformative" variant uses rare codes, so frequency tests can still flag it when the swapped counts differ enough; treat its class as provisional.

## What you can and cannot claim yet
Can claim (with the evidence in paper/week2): wrong repairs on a frequency-preserving recoding pass every marginal and
well-formedness baseline but are blocked by the joint test; benign evolution is flagged by distribution-based gates but not by SemGuard; some
drifts (timezone shifts, rare-code swaps, contaminated history) are invisible to every history-based gate.
Cannot claim yet: statistical significance (dev split, about 20 instances per scenario, the oracle accuracies share instances); the LLM results (20 instances);
the final detectability class of every row (compare observed with predicted in Table 3 after the test run).

Key sentence for the paper: a pure label permutation with no numeric correlate cannot be detected from history, because no statistic
of the history distinguishes the two labellings. At least two team members must be able to explain this in the viva.