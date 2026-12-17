# Methods (DRAFT, Week 2) - edit in your own words; fill numbers from results.csv

## 3.1 Problem setting
A pipeline stage consumes batches of a table. At time t the upstream source changes so that the schema is unchanged
but the *meaning* of some values changes (silent semantic drift). A proposer (an LLM, or an oracle that is correct with
probability p) suggests a repair R. A **gate** decides *accept*, *reject* or *escalate* using only (i) the repair,
(ii) the incoming drifted batch and (iii) clean history. We evaluate every gate on identical proposals.
Metrics: silent-corruption rate SCR = P(repair wrong | accepted); false-positive rate FPR = P(rejected or escalated | repair correct);
escalation rate; latency.

## 3.2 Scenario generator
Eight scenarios with exact ground truth (the intended repair reproduces the clean table; checked by `validate_instance`):
D1 unit scaling, D2 null-sentinel change, D3 timezone shift, D4 category renumbering, D5 column swap, D6 compound,
D7 benign evolution (batch from a different part of the month; the correct repair is a no-op), D8 contaminated history
(the same drift already affected the later half of history). Seeds 0-99 form the development split and seeds >= 1000 the
test split; thresholds are tuned on development seeds only and frozen before the test run.

## 3.3 Mined invariants
From clean history we mine: (1) dtype per column; (2) value range with a 5% span margin; (3) null/empty-string profile;
(4) ordering relations a <= b that hold on >= 99.9% of rows (float/float or datetime/datetime columns only, >= 10 distinct
values, strictly ordered on >= 50% of rows); (5) arithmetic identities target = sum of components. The component set is chosen
by local search (single and pair toggles) minimising the L1 residual, which is robust to rows that break the identity; the
tolerance is learned from the 99th percentile of residuals on conforming rows and the allowed violation rate is learned from
history (real taxi totals satisfy the identity on only about 74% of rows); targets need >= 20 distinct values;
(6) approximate functional dependencies between low-cardinality columns (confidence >= 0.97 and >= 0.05 above the majority baseline);
(7) Spearman rank-correlation structure between rich numeric columns, estimated **per batch** (pooling batches mixes regimes
when history is contaminated). **Stability check:** invariants are re-mined on the earlier half of history and kept only if they
also hold on the later half.

## 3.4 Joint category-numeric test
For every (categorical column, numeric column) pair with eta^2 >= tau on history, and for every level with at least n_min rows:
(a) *level-shift test*: two-sample KS test of the batch vs history within the level, Holm-corrected across all tests,
flagged only if the Holm-adjusted p < alpha **and** the effect size (Wasserstein-1 distance / std of the numeric column) >= delta;
(b) *level-permutation statistic*: build the cost matrix of Wasserstein distances between batch level i and history level j,
solve the minimum-cost assignment, and flag a relabelling when the per-level gain over the identity labelling is >= delta_perm.
The assignment also yields a suggested mapping, which is returned to the proposer as a counterexample. The same stability
check is applied (pairs that fail on later history are dropped).

## 3.5 Metamorphic relations (no ground truth needed)
Row count and index preserved; **locality** (columns the repair does not target are unchanged); **order invariance**
(shuffling rows commutes with the repair); **idempotence** for null normalisation and no-op; **inverse consistency** for
reversible repairs (unit scale, timezone, remap, swap).

## 3.6 Gates compared
B0 accept all. B1 schema diff + sandbox + small-sample check with loose ranges (DriftMender-style). B2 per-column KS and PSI.
B3 history-overlap (value range, value domain, null rate; AVH-style, implemented from the published idea). B4 automatic
column profile with Great-Expectations-style expectations (custom profiler; mean within 4 standard errors, std within a factor).
B5 well-formedness + metamorphic relations only. **SemDriftGuard**: repaired batch must satisfy all mined invariants and pass the
joint test and the metamorphic relations; the decision is deterministic (no LLM, no tuned confidence score).

## 3.7 Counterexample feedback
On rejection SemDriftGuard returns the violated invariant, up to three failing rows and (for the joint test) the suggested mapping.
Two feedback types are compared with no feedback: invariant-derived and generic ("your repair failed").
