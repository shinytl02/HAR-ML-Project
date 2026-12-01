# Experiments

## Experiment 1: Feature selection (Q1 / H1), 권희석 — `exp1_feature_selection/`
Logistic Regression on 91 features; four selectors × k (ANOVA, Mutual Information, Random Forest importance, ANOVA + correlation filter).

| Setting | Features | Test F1 | Train time |
|---|---|---|---|
| All features | 91 | 0.596 | 26.5 s |
| ANOVA + correlation filter | 20 | 0.595 | 8.3 s (−69%) |

At 364 features (from `models/`): Logistic Regression 0.647 → 0.665 and Support Vector Machine 0.675 → 0.703 with k = 250 (prediction time −27%). Random Forest is best with all features. → **H1 supported for Logistic Regression and Support Vector Machine, rejected for Random Forest.**

## Experiment 2: Training data size (Q2 / H2) — `exp2_data_size/`
- `exp5_data_size_analysis.ipynb` (강민수): original run, Random Forest, 91 features
- `exp2_v2_364feat_3models_colab.py`: extended run, 364 features, all three models. Training subjects 25% / 50% / 100% × (all features vs SelectKBest), 3 seeds; k chosen by CV inside the sampled subjects only. Output: `exp2_v2_colab_output.txt`

| Δ F1 (selection − all) | 25% (10 subj.) | 50% (21) | 100% (42) |
|---|---|---|---|
| Logistic Regression | **+0.061** | +0.040 | +0.016 |
| Support Vector Machine | +0.012 | +0.003 | +0.028 |
| Random Forest | −0.023 | −0.023 | −0.034 |

→ **H2 depends on the model:** supported for Logistic Regression, no consistent trend for Support Vector Machine, rejected for Random Forest.

## Temporal context + HMM smoothing — `temporal_context_hmm/`
`colab_hmm_order_shuffle.py` (Colab cells 1–6):
- Activity blocks are shuffled within each subject, so no model can memorize the fixed activity order. 3 runs.
- Context width w, number of features k and HMM stay probability are chosen by subject-wise CV.
- HMM transitions are uniform across activities, so the activity order cannot be learned.
- Outputs: `colab_output_18_14class.txt`, `colab_output_15class.txt`

## Analyses — `analysis/` (run from the repository root)
| Script | Purpose | Output |
|---|---|---|
| `shuf.py` | Activity-order check: original vs shuffled order | `evaluation/results/order_check_14class.csv` |
| `run15.py` | 15 classes (eating merged, drinking separate) | `evaluation/results/drinking_15class_flat.log` |
| `hier15.py` | Hierarchical drinking-vs-eating classifier | `evaluation/results/drinking_15class_hierarchical.log` |
| `random_vs_subject_split.py` | Random split vs subject-wise split | `evaluation/results/random_vs_subject_split.csv` |
