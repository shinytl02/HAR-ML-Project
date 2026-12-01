# Evaluation

## Results — `results/`
| File | Content |
|---|---|
| `baseline_91feat.csv` | Baseline models, 18 / 15 / 14 classes |
| `finetuned_364feat.csv` | Fine-tuned models, 18 / 15 / 14 classes |
| `rf_hmm_local_rerun.csv` | Random Forest + context + HMM, 3 shuffled runs (local reproduction of the Colab results) |
| `order_check_14class.csv` | Original vs shuffled activity order (0.910 → 0.848) |
| `random_vs_subject_split.csv` | Random split 0.896 vs subject-wise split 0.714 |
| `perclass_18.csv`, `perclass_14.csv` | Per-class F1 before and after HMM |
| `drinking_15class_*.log` | Drinking analysis (F1 0.377 flat / 0.467 hierarchical) |

The Logistic Regression and Support Vector Machine HMM results and Experiment 2 were run in Colab. Their outputs are under `experiments/`.

## Figures — `figures/`
Pipeline, Baseline vs Fine-tuned per model (`fig_ft_*`), stages per class count (`fig_stages*`), final comparison (`fig_classes`), Experiment 2 (`fig_exp2_delta`), order check, confusion matrices, per-class F1.

## Scripts — `scripts/` (run from the repository root)
`final_preds.py 18` / `final_preds.py 14` → `make_figs.py`, `ft_figs.py`, `stages.py`, `pipeline2.py`
