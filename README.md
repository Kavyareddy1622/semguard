# SemDriftGuard: verifying LLM-proposed repairs of silent semantic drift

Final-year project. A repair proposed for a silent semantic drift (names and types unchanged, meaning changed) is accepted, rejected or
escalated by a *gate*. We compare six baseline gates (B0-B5) with SemDriftGuard (mined invariants + joint category-numeric test + metamorphic
checks + history-health escalation) on identical repairs, on real NYC taxi data with injected drift and exact ground truth.

## Setup (Windows PowerShell; always activate the virtual environment first)
```
python -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/setup_check.py ; python scripts/make_data.py
python -m pytest -q
```

## Reproduce every number, table and figure (in this order)
| Step | Command | Output |
|---|---|---|
| Validate generators | `python scripts/validate_generators.py --split dev --n 100` and `--split test --n 200` | `results/generator_validation_*.csv` |
| Tune thresholds (dev only) | `python scripts/tune_thresholds.py --n 12 --n-holdout 12 --workers 4` (checkpointed, resumable) | `results/tuned_thresholds.yaml` -> copy into `config.yaml`, then FREEZE |
| History-health limits | `python scripts/check_history_health.py --seeds 200 --test-seeds 200` | `results/history_health_check.csv` |
| Main grid (test split) | `python scripts/run_grid.py --split test --n 200 --workers 4 --resume` | `results/results_test.csv` |
| Ablation | `python scripts/run_ablation.py --split test --n 100 --workers 4` | `results/ablation_test.csv` |
| Feedback experiment (RQ3) | `python scripts/run_feedback_experiment.py --n 60 --seed-start 1000 --resume` (needs `ollama serve`) | `results/feedback_experiment.csv` |
| Tables and statistics | `python scripts/analyze_results.py` | `results/tables/*.csv`, `week4_tables.md` |
| Figures | `python scripts/make_figures.py` | `results/figures/*.png` |
| Interactive app | `python -m streamlit run app/Home.py` | 5 pages |

Development split = seeds 0-99 (all tuning and design choices); test split = seeds >= 1000 (run once, after the freeze).
After the freeze do not edit: `scenarios/generators.py`, `scenarios/synthetic.py`, `proposers/oracle.py`, `config.yaml`.

## Layout
`interfaces.py` shared dataclasses | `config.yaml` every seed and threshold | `scenarios/` generators D1-D8 | `invariants/` miner, joint test, history health |
`gates/` B0-B5 and SemDriftGuard | `proposers/` oracle, local LLM (cached) | `harness/` templates, sandbox, grid, statistics, counterexample loop |
`scripts/` experiments and analysis | `app/` Streamlit | `paper/` drafts, data card | `tests/`

## Metrics (all pooled; a ratio with no accepted repair is undefined, never 0)
WrongAccept = P(accepted and wrong) | CorrectBlocked = P(blocked and correct) | SCR = P(wrong | accepted) | FPR = P(blocked | correct) | Escalation | latency.
Statistics: 95% cluster bootstrap over instances (the three oracle accuracies share an instance), exact McNemar on the weakest oracle,
Wilcoxon on per-instance latency, Holm correction across the baselines.

## Windows notes
Run commands one at a time; use `python -m streamlit`; long runs are resumable (`--resume`) and tolerate antivirus file locks.
