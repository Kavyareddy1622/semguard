# 4. Results

## 4.1 Experimental Protocol and Generator Validation
All primary evaluations were run on the frozen held-out test split (seeds 1000–1199; 200 instances per scenario across D1–D8, totaling 1,600 instances and 4,800 paired decisions per gate across oracle accuracies p ∈ {0.5, 0.75, 0.9}; 33,600 gate decisions in total). Before running the grid, `validate_generators.py` confirmed 100% pass rates across all 1,600 test instances (14 scenario–variant cells): every intended repair reproduced the exact clean table (`ground_truth_ok = 1.0`), every drift altered the target data as intended (`change_ok = 1.0`), and every oracle wrong repair remained genuinely incorrect (`wrong_is_wrong = 1.0`). Uncertainty is reported using 95% cluster-bootstrap confidence intervals (B = 2,000, clustered by instance), and paired gate comparisons use Holm-adjusted bootstrap and McNemar p-values.

## 4.2 Overall Gate Performance (Table 1 & Table 2)
Across all eight scenarios (D1–D8), SemDriftGuard achieves the lowest silent corruption of any gate:

| Gate | WrongAccept [95% CI] | CorrectBlocked [95% CI] | SCR [95% CI] | FPR [95% CI] | Escalation [95% CI] | Median Latency (s) |
|---|---|---|---|---|---|---|
| B0 (Accept-All) | 0.279 [0.263, 0.296] | 0.000 [0.000, 0.000] | 0.279 [0.263, 0.296] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 |
| B1 (Schema+Sandbox) | 0.231 [0.215, 0.248] | 0.005 [0.002, 0.008] | 0.244 [0.228, 0.261] | 0.006 [0.003, 0.011] | 0.000 [0.000, 0.000] | 3.252 |
| B2 (KS + PSI) | 0.080 [0.069, 0.091] | 0.091 [0.079, 0.105] | 0.112 [0.098, 0.127] | 0.127 [0.109, 0.146] | 0.009 [0.006, 0.013] | 0.130 |
| B3 (History Overlap) | 0.179 [0.164, 0.194] | 0.009 [0.005, 0.013] | 0.201 [0.184, 0.217] | 0.012 [0.007, 0.019] | 0.000 [0.000, 0.000] | 0.177 |
| B4 (Profile) | 0.058 [0.049, 0.068] | 0.096 [0.083, 0.110] | 0.085 [0.072, 0.099] | 0.134 [0.116, 0.153] | 0.000 [0.000, 0.000] | 0.075 |
| B5 (Well-Formed+Meta) | 0.253 [0.237, 0.270] | 0.000 [0.000, 0.000] | 0.260 [0.243, 0.277] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.071 |
| **SemDriftGuard** | **0.055 [0.046, 0.064]** | **0.095 [0.082, 0.108]** | **0.080 [0.068, 0.094]** | **0.131 [0.114, 0.150]** | **0.125 [0.109, 0.142]** | **3.170** |

* **Paired significance (Table 2):** SemDriftGuard significantly reduces `WrongAccept` compared to B0 (−0.224), B5 (−0.198), B1 (−0.177), B3 (−0.124), and B2 (−0.025; all Holm-adjusted bootstrap and McNemar p ≤ 0.006). Against B4, overall pooled `WrongAccept` is slightly lower (−0.004 [−0.009, 0.001], Holm p = 0.159), and `CorrectBlocked` is statistically indistinguishable (−0.002 [−0.005, 0.001], Holm p = 0.271).
* **Separating contaminated history (D1–D7 vs. D8):** Almost all of SemDriftGuard's `CorrectBlocked` (0.095) and `Escalation` (0.125) come from D8 (contaminated history), where SemDriftGuard's history-health check escalates 100% of batches (1.000 escalation rate) rather than trusting a poisoned baseline. On clean-history scenarios (D1–D7; 1,400 instances), SemDriftGuard achieves `WrongAccept = 0.063 [0.052, 0.073]`, `SCR = 0.080 [0.067, 0.094]`, `CorrectBlocked = 0.004 [0.001, 0.007]`, `FPR = 0.005 [0.001, 0.010]`, and `0.000` escalation. By contrast, B2 and B4 reject D8 silently (`0.000` escalation) rather than flagging the corrupted history.
* **Proposer strength (Figure 2a):** SemDriftGuard maintains the lowest `WrongAccept` across all three oracle accuracies: 0.093 at p = 0.50 (vs. B0 0.493, B2 0.137, B4 0.097), 0.050 at p = 0.75 (vs. B0 0.245, B2 0.074, B4 0.054), and 0.022 at p = 0.90 (vs. B0 0.099, B2 0.028, B4 0.024).

## 4.3 Scenario-Wise Breakdown and the Central Class-C Result (Table 3)
* **Unit scaling (D1), null sentinels (D2), and column swaps (D5):** SemDriftGuard achieves `0.000` `WrongAccept` and `0.000` `CorrectBlocked` on D1, D2, and D5. On D5 (`PULocationID` ↔ `DOLocationID` and datetime swaps), SemDriftGuard blocks 100% of wrong repairs (`0.000` SCR), whereas B2 and B4 leave `0.025` `WrongAccept` (`0.032` SCR). On D2 (`empty` string variant), B2 misses 100% of wrong repairs (`DetectWrong = 0.00`), while SemDriftGuard blocks 100%.
* **Frequency-preserving category recoding (Class C — D4 `balanced`):** This is the core test of SemDriftGuard's joint category–numeric gate. Across all 72 `D4-balanced` test instances (`trip_class`, ~50/50 split), we separately evaluated correct repairs, collapsing wrong repairs, and frequency-preserving uncorrected swaps:
  * **Correct repairs:** B0, B2, B4, B5, and SemDriftGuard block `0/72` (`0.00 [0.00, 0.05]`); B3 blocks `1/72` (`0.01`).
  * **Collapsing wrong repairs:** B2, B4, B5, and SemDriftGuard block `72/72` (`1.00 [0.95, 1.00]`); B3 blocks `1/72`.
  * **Uncorrected frequency-preserving swaps:** B0, B2, B4, and B5 block `0/72` (`0.00 [0.00, 0.05]`), and B3 blocks `1/72` (`0.01 [0.00, 0.07]`). **SemDriftGuard blocks `72/72` (`1.00 [0.95, 1.00]`)**.
  * In the paired test grid (Table 3, Class C), this translates to `DetectWrong = 1.00 [1.00, 1.00]` for SemDriftGuard vs. `0.46 [0.27, 0.67]` for B2, B4, and B5, and `0.00` for B1 and B3.
* **Benign evolution (D7):** With `skip_datetime: true` enabled for marginal/profile baselines, B2 (`0.000`), B4 (`0.038`), and SemDriftGuard (`0.025`) all keep `CorrectBlocked` low on D7 while blocking 100% of spurious over-reaction repairs (`WrongAccept = 0.000`).
* **Honest blind spots (Class D):** On D3 (uniform timezone shift), every gate matches B0 (`WrongAccept = 0.287`, `SCR = 0.287`) because shifting pickup and dropoff timestamps together preserves `pickup <= dropoff` and all non-temporal distributions. On D4 `uninformative` (rare payment codes 3 ↔ 4), SemDriftGuard detects `55.9%` (`0.56 [0.38, 0.74]`) of wrong repairs, leaving `0.043` `WrongAccept` on D4 overall; on D6 (compound drifts containing a D3 step), both B4 and SemDriftGuard have `0.108` `WrongAccept`.

## 4.4 Ablation Study (Figure 1)
Evaluated across 800 test instances (2,400 decisions per variant; seeds 1000–1099):
* **Full SemDriftGuard:** `WrongAccept = 0.055 [0.043, 0.068]`, `DetectWrong = 0.788`, `CorrectBlocked = 0.098`, `Escalation = 0.125`.
* **Largest contributors to blocking wrong repairs:**
  * Removing the **joint test** (`- joint test`) raises `WrongAccept` from `0.055` to `0.076` (`DetectWrong` drops from `0.788` to `0.707`).
  * Removing **range invariants** (`- range`) raises `WrongAccept` to `0.079` (`DetectWrong = 0.696`).
  * Using **invariants only** (no joint test or metamorphic checks) yields `WrongAccept = 0.081`, while **joint test only** yields `WrongAccept = 0.100` (`DetectWrong = 0.614`), confirming that mined invariants and the joint test are complementary.
  * Removing **ordering invariants** (`- ordering`) raises `WrongAccept` modestly to `0.057`.
* **Role of history health:** Removing `- history health` drops `Escalation` from `0.125` to `0.000` and `CorrectBlocked` from `0.098` to `0.003`, but increases `WrongAccept` from `0.055` to `0.080` because contaminated D8 batches are no longer escalated.
* **Redundancy across overlapping families:** Individually dropping `arithmetic`, `dtype`, `null_profile`, `fd`, `rankcorr`, `scale`, or `metamorphic` keeps pooled `WrongAccept` at `0.055` because multiple invariant families backstop the same failures (dropping `scale` slightly lowers `CorrectBlocked` from `0.098` to `0.095`).

## 4.5 Counterexample Feedback Loop & Local LLM Evaluation (Figure 2b)
We evaluated a 2-attempt repair loop using the local 3B model (`qwen2.5-coder:3b`) on 60 test instances (D1–D6, seeds 1000–1059) under three feedback modes: `none` (1 attempt), `generic` (plain rejection message), and `invariant` (SemDriftGuard's structured counterexample):

| Feedback Mode | Instances | First-Pass Rejected | Accepted Correct | Silent Corruption | Escalated | Recovered | Mean Attempts |
|---|---|---|---|---|---|---|---|
| `none` | 60 | 40.0% | 28.3% | 31.7% | 40.0% | 0.0% | 1.0 |
| `generic` | 60 | 40.0% | 35.0% | 31.7% | 33.3% | 6.7% (4/60) | 1.4 |
| `invariant` | 60 | 40.0% | 28.3% | 33.3% | 38.3% | 0.0% (0/60) | 1.4 |

* **Honest negative finding on 3B self-correction:** While SemDriftGuard reliably catches 40.0% of erroneous first-pass proposals and escalates unsafe repairs rather than letting them corrupt the table, the 3B model struggled to exploit structured counterexamples in a single retry (`0/60` recovered under `invariant` vs. `4/60` recovered under `generic`, all on D5). Inspection of retry traces shows the 3B model frequently over-edits or emits malformed/degenerate repairs (e.g., swapping a column with itself) when given detailed violation strings. This suggests that deterministic gating provides immediate safety regardless of proposer size, whereas counterexample-guided retry likely requires a stronger reasoning model.
* **Dev-split LLM check (`llm_first20.csv`):** On the 20-instance dev smoke test, `qwen2.5-coder:3b` achieved 20% first-pass accuracy (B0 `WrongAccept = 0.800`), and SemDriftGuard reduced `WrongAccept` to `0.450` with `0.000` `CorrectBlocked`.

## 4.6 Threshold Sensitivity & Latency
* **Default vs. tuned B2 check (`check_tuned_ckpt.csv`):** Because `config.yaml` retained default thresholds during the frozen test run, we verified B2 default vs. dev-tuned thresholds across all 1,600 test instances. `CorrectBlocked` was identical (`0.1250` vs. `0.1250`) and `DetectWrong` differed by only 0.69 percentage points (`0.7156` default vs. `0.7225` tuned), confirming that default thresholds do not disadvantage the baseline.
* **Latency:** SemDriftGuard's median decision latency is `3.170 s` (mean `2.388 s`), faster than sandbox-based B1 (median `3.252 s`, mean `3.349 s`), though slower than lightweight marginal gates B2 (`0.130 s`), B3 (`0.177 s`), B4 (`0.075 s`), and B5 (`0.071 s`) due to invariant mining and joint-test computation per history.
