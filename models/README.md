# Models

Three models, each trained and evaluated independently (no ensemble).
All tuning uses subject-wise 5-fold cross-validation (GroupKFold) on Train+Val (42 subjects). The test set (8 subjects) is evaluated only once.

## Baseline (91 watch-accelerometer features, default settings, trained on Train)
| Model | Settings | 18 classes | 15 classes | 14 classes |
|---|---|---|---|---|
| Logistic Regression | multinomial, L2, C = 1, standardized | 0.604 | 0.658 | 0.676 |
| Support Vector Machine | RBF, C = 1, γ = scale, standardized (linear kernel: 0.585) | 0.625 | 0.687 | 0.700 |
| Random Forest | 100 trees, max_features = sqrt, no depth limit (train F1 1.00 → overfitting) | 0.612 | 0.668 | 0.682 |

Script: `baseline_91feat.py` → `evaluation/results/baseline_91feat.csv`

## Fine-tuning (364 features, trained on Train+Val)
| Model | Search space | Final setting | 18 classes |
|---|---|---|---|
| Logistic Regression | C ∈ {0.01, 0.1, 1, 10}, k ∈ {150, 200, 250, 300, 364}; also tried QuantileTransformer, L1, Mutual Information (all worse) | k = 250, C = 1 | 0.665 |
| Support Vector Machine | kernel ∈ {linear, RBF}, C ∈ {1, 3, 10, 30, 100}, γ ∈ {scale, 0.001, 0.003}, k ∈ {100, 150, 200, 250, 364} | RBF, k = 250, C = 30, γ = 0.001 | 0.703 |
| Random Forest | trees ∈ {100, 300, 500}, max_depth ∈ {10, 20, None}, max_features ∈ {sqrt, log2, 0.02, 0.05}, min_samples_leaf ∈ {1, 3}, criterion ∈ {gini, entropy}, k ∈ {200, 250, 364} | 500 trees, log2, leaf = 1, gini, all 364 | 0.713 |

- `notebooks/`: Colab notebooks with the tuning runs (validation search → cross-validation → final test). `2_SVM_14class_context.ipynb` also contains the first 14-class and temporal-context runs.
- `finetuned_364feat.py`: applies the 18-class settings to 18 / 15 / 14 classes → `evaluation/results/finetuned_364feat.csv` (15 classes: 0.744 / 0.797 / 0.776, 14 classes: 0.769 / 0.817 / 0.810)
