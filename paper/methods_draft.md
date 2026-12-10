# 3. Method (DRAFT - rewrite in your own words; numbers come from the frozen test run)

## 3.1 Problem setting and metrics
A pipeline stage consumes a batch of a table. At time t the upstream source changes so that names and types are
unchanged but the *meaning* of some values changes (silent semantic drift). A proposer (an LLM, or an oracle that is
right with probability p) suggests a repair R. A **gate** returns accept, reject or escalate using only the repair,
the drifted batch and clean history; no ground truth is available at run time. All gates are evaluated on identical
proposals (paired design).

Metrics. SCR = P(wrong | accepted). FPR = P(rejected or escalated | repair correct). Because SCR is conditional on
acceptance, a gate that rejects everything has an undefined or flattering SCR, so we also report two unconditional rates over
all proposals: WrongAccept = P(accepted and wrong) and CorrectBlocked = P(blocked and correct). We additionally report the
escalation rate and the latency per decision.

## 3.2 Data
NYC Yellow Taxi trip records, January 2024: 20,000 rows sampled with a fixed seed after removing impossible trips.
One derived column, trip_class (1 = short, 2 = long trip, split at the median distance), is exactly balanced and is used for
the frequency-preserving recoding scenario. An instance consists of 4 clean history batches and 1 current batch of 2,000 rows.
Seeds 0-99 form the development split (used for all threshold tuning); seeds >= 1000 form the test split (run once, after freezing).
Real data are not perfectly clean: total_amount equals the sum of its fee components on only about 74% of rows, because congestion
and airport fees are recorded inconsistently. The miner therefore learns the allowed violation rate from history instead of assuming exact identities.

## 3.3 Scenarios (exact ground truth)
Each scenario stores the drifted batch, the clean batch and the intended repair; the intended repair reproduces the clean table (checked for every instance).
D1 unit scaling; D2 null-sentinel change (empty string or -1); D3 timezone shift; D4 category renumbering with three variants
(payment-type swap 1<->2, which also changes code frequencies; payment-type swap 3<->4 of two rare codes with identical numeric behaviour;
and a frequency-preserving swap of the balanced trip_class codes); D5 column swap; D6 two simultaneous drifts (compound repair);
D7 benign evolution (the batch comes from the last third of the month; the correct repair is a no-op); D8 contaminated history
(the same unit drift already affected the later half of history).

## 3.4 Proposers
Oracle: returns the intended repair with probability p in {0.5, 0.75, 0.9}; otherwise a plausible wrong repair (wrong scale factor,
wrong offset, wrong sentinel, wrong code map, wrong column pair, or a wrong step of a compound repair). For a two-code column, two failure
modes occur with equal probability: a collapsing map, and leaving the swap uncorrected. For D7 the wrong repair is an over-reaction (a spurious unit scaling).
Local LLM: Qwen2.5-Coder 3B (4-bit, via Ollama, temperature 0, fixed seed). The prompt contains only drift evidence (type changes, marginal shifts,
violated mined rules, joint-test findings) and the template list; the model returns JSON that is validated against the allowed templates
and existing columns, with one retry. Every response is cached on disk by hash of (model, prompt, options).

## 3.5 Mined invariants
Learned from clean history only. (1) dtype per column; (2) value range with a 5% span margin; (3) null and empty-string profile;
(4) ordering a <= b (float/float or datetime/datetime, >= 10 distinct values, holds on >= 99.9% of rows, strict on >= 50%);
(5) arithmetic identities target = sum of components, with the component set chosen by a robust L1 local search (single and pair toggles),
the tolerance learned on conforming rows and the allowed violation rate learned from history; targets need >= 20 distinct values to avoid
coincidental identities; (6) approximate functional dependencies between low-cardinality columns; (7) Spearman rank-correlation structure,
estimated per batch (pooling batches would mix regimes when history is contaminated); (8) robust location and scale: the median and 90th percentile
of each continuous column must stay within the band seen across historical batches, which catches rescaling that rank-based rules cannot see.
Stability check: invariants are re-mined on the earlier half of history and kept only if they also hold on the later half.

## 3.6 Joint category-numeric test
For every (categorical, numeric) pair with eta^2 >= tau in history, and every level with at least n_min rows:
(a) level-shift test: two-sample KS test of batch vs history within the level, Holm-corrected over all tests, flagged only if the adjusted p < alpha and the
effect size (Wasserstein-1 distance divided by the numeric column's standard deviation) >= delta; (b) level-permutation statistic: the cost matrix of
Wasserstein distances between each batch level and each history level is solved by minimum-cost assignment, and a relabelling is flagged when its per-level gain over the identity
labelling is >= delta_perm. The assignment yields a suggested mapping that is returned to the proposer as a counterexample. The same stability check is applied.

## 3.7 Metamorphic relations
No ground truth needed: row count and index preserved; locality (untouched columns unchanged); order invariance (shuffling rows commutes with the repair);
idempotence for null normalisation and no-op; inverse consistency for reversible repairs.

## 3.8 Baseline gates
B0 accepts everything. B1: schema diff, sandbox execution and a 100-row sample check with loose ranges (DriftMender-style validation; null-rate tolerance is
max(5 points, 4 binomial standard errors)). B2: per-column KS test (with an effect-size floor) and PSI on history-quantile bins for continuous
columns, and PSI over category proportions for low-cardinality columns. B3: history-overlap constraints (value range, value domain, null rate; implemented from the published idea of
Auto-Validate-by-History). B4: automatic column profile with Great-Expectations-style expectations (custom profiler; mean within 4 standard errors and std within a factor for continuous columns,
category proportions for low-cardinality columns). B5: well-formedness plus metamorphic relations, no mined invariants.
Calibration note: in a first run B2 and B4 rejected 22-73% of correct repairs because quantile bins and standard-deviation tests collapse on near-constant columns
(for example a surcharge that is 1.0 on 99.9% of trips). We treated this as a flaw in how the baselines handle low-cardinality columns, fixed it,
and report false-positive rates for every gate so that no baseline is a straw man.

## 3.9 SemGuard
Decision procedure (deterministic; no LLM, no tuned confidence score): execute the repair; if a metamorphic relation fails, reject; if any stable mined invariant
is violated by the repaired batch, reject (preferring a violation that can show failing rows); if the joint test finds a level shift or relabelling, reject; if no usable
invariant exists, escalate; otherwise accept. On rejection the violated invariant, up to three failing rows, and (for the joint test) the suggested mapping are returned.
Variants with one invariant family removed, without the joint test, without metamorphic checks and without the stability check serve as ablations.

## 3.10 Analysis plan (to complete in Week 4)
95% bootstrap confidence intervals over instances; McNemar's test for paired accept/reject outcomes; Wilcoxon signed-rank test for latency; Holm correction across
comparisons; effect sizes. Thresholds are tuned on the development split only, recorded in config.yaml and frozen before the test run.

## 3.11 Known limitations (carry into Section 8)
Drifts are injected into real data rather than taken from real incidents. Results with the oracle proposer assume a model of how repairs fail. Class-D drifts
(for example a timezone shift, or a swap of two codes with identical numeric behaviour) are invisible to any check based on history; a contaminated history weakens
every history-based gate. One dataset family, one local LLM, tabular data only; no streaming or multi-hop propagation.