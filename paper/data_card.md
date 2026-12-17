# Data card: SemDrift-Eval (SemDriftGuard evaluation suite)

**Source data.** NYC Yellow Taxi trip records, January 2024 (NYC TLC open data). 20,000 rows sampled with a fixed seed after removing impossible trips
(non-positive fare or distance, dropoff before pickup, trips over 4 hours, trips outside January). 16 columns plus one derived column, `trip_class`
(1 = short, 2 = long trip, split at the median distance), which is exactly balanced and is used for the frequency-preserving recoding scenario.
Null rates: `passenger_count`, `congestion_surcharge`, `airport_fee` 4.1%; all other columns 0%. A TPC-H `orders` sample (20,000 rows) is generated but not used by any scenario.

**Known data quirk.** `total_amount` equals the sum of its fee components on only about 74% of rows (congestion and airport fees are recorded inconsistently); mined identities therefore learn their allowed violation rate from history.

**Instance.** 4 clean history batches + 1 current batch of 2,000 rows each, drawn without replacement from the sample with a fixed seed. An instance stores the clean batch,
the drifted batch, the history, the scenario parameters and the intended repair; applying the intended repair to the drifted batch reproduces the clean batch exactly (checked by `scripts/validate_generators.py`).
Development seeds 0-99; test seeds >= 1000.

| ID | Drift | Variants / parameters | Intended repair | Provisional class |
|---|---|---|---|---|
| D1 | Unit scaling | column in {fare, tip, total, distance}; factor x100 or x1000 | `unit_scale` 1/factor | A |
| D2 | Null-sentinel change | `passenger_count`: null -> empty string, or -> -1 | `null_normalize` | A |
| D3 | Timezone shift | pickup and dropoff shifted by -8, -5, 3, 4 or 8 hours | `timezone_convert` | D |
| D4 | Category renumbering | payment 1<->2 (frequencies change); payment 3<->4 (rare codes, identical numeric behaviour); `trip_class` 1<->2 (frequency-preserving) | `code_remap` | A / D / C |
| D5 | Two columns swapped | fare<->total, pickup<->dropoff, tip<->tolls, PULocationID<->DOLocationID | `column_swap` | B (PU<->DO to be determined) |
| D6 | Two simultaneous drifts | two of D1-D3 | `compound` | A |
| D7 | Benign evolution | batch drawn from the last third of the month; nothing to repair | `noop` | N |
| D8 | Contaminated history | the same unit drift (x100 or x1000) already affects the later half of history | `unit_scale` | D (reported as class H in the analysis) |

Classes: A visible to column-level checks; B needs cross-column relations; C needs the joint category-numeric test; D invisible to history-based checks; N benign;
H contaminated history (analysed separately because history-level gates may block everything there).

**Proposers.** Oracle with accuracy p in {0.5, 0.75, 0.9}: otherwise a plausible wrong repair (wrong factor, offset, sentinel, code map, column pair, a wrong step of a compound,
and for two-code columns either a collapsing map or an uncorrected swap). Local LLM (Qwen2.5-Coder 3B via Ollama) with cached outputs; its prompt contains no benchmark-specific parameters.

**Limitations.** Drift is injected into real data, not taken from real incidents; one dataset family; tabular data only; the oracle encodes assumptions about how repairs fail;
the history-health check only reacts to scale contamination of about 10x or more.
