# HAR-ML-Project

## Project Overview
Human Activity Recognition (HAR) using Smartphone and Smartwatch Sensor Data, and an analysis of how feature selection affects classification performance.

Ajou University, Machine Learning Team Project, Team 3
TUN LIN (Team Lead), SHWE WUTT MHONE, SHWE YIN MIN OO, 권희석, 강민수

- Dataset: WISDM Smartphone and Smartwatch Activity and Biometrics Dataset
- Task: 18-class classification (plus 15- and 14-class analyses)
- Models: Logistic Regression, Support Vector Machine, Random Forest (each trained and evaluated independently)
- Research Question: How does feature selection affect classification performance and computational efficiency under limited training data?
  - **Q1 (H1):** Does feature selection maintain performance while improving computational efficiency?
  - **Q2 (H2):** Is the effect of feature selection stronger when training data is limited?

## Pipeline
```mermaid
%%{init: {'theme': 'neutral'}}%%
flowchart TB
    subgraph P["① Data preparation"]
        direction LR
        A["WISDM dataset<br/>50 subjects · 18 activities"] --> B["Feature fusion<br/>4 sensors → 364 features"]
        B --> C["Quality check<br/>duplicate files → NaN"]
        C --> D["Subject-wise split<br/>Train 35 · Val 7 · Test 8"]
    end
    subgraph T["② Training — settings chosen by subject-wise 5-fold CV on 42 subjects"]
        direction LR
        E["Temporal context<br/>neighbor-window mean/std"] --> F["Imputation +<br/>standardization"]
        F --> G["Feature selection<br/>SelectKBest"]
        G --> M1["Logistic Regression"]
        G --> M2["Support Vector Machine"]
        G --> M3["Random Forest"]
    end
    subgraph V["③ Post-processing & evaluation — test set (8 subjects) used once"]
        direction LR
        H["HMM smoothing<br/>activities persist over time"] --> J["Evaluation<br/>Macro F1 · Accuracy · Time"]
    end
    P --> T --> V
    classDef key fill:#1f3a5f,color:#ffffff,stroke:#1f3a5f
    class G key
```

- **Feature fusion:** watch/phone × accelerometer/gyroscope, 91 features each.
- **Quality check:** the phone-accelerometer files of 6 subjects are byte-identical copies of subject 1610's file, so they are set to NaN and imputed with training medians.
- **Temporal context + HMM smoothing:** activity blocks are shuffled within each subject during evaluation, so no model can memorize the fixed activity order.

## Results (Test Macro F1)
| Classes | Model | Baseline (91 feat., default) | Fine-tuned (364 feat., CV) | Final (+ context + HMM) |
|---|---|---|---|---|
| 18 | Logistic Regression | 0.604 | 0.665 | 0.713 |
| | Support Vector Machine | 0.625 | 0.703 | 0.780 |
| | Random Forest | 0.612 | 0.713 | **0.783** |
| 15 (4 eating merged) | Logistic Regression | 0.658 | 0.744 | 0.796 |
| | Support Vector Machine | 0.687 | 0.797 | **0.853** |
| | Random Forest | 0.668 | 0.776 | 0.849 |
| 14 (eating + drinking merged) | Logistic Regression | 0.676 | 0.769 | 0.823 |
| | Support Vector Machine | 0.700 | 0.817 | 0.871 |
| | Random Forest | 0.682 | 0.810 | **0.903** |

- **Final:** mean of 3 runs with the activity order randomly shuffled within each subject. The raw data lists every subject's activities in the same order, so wide temporal context lets a model memorize the order (0.910 → 0.848 once the order is shuffled).
- **Why 15 and 14 classes:** most errors come from eating soup/chips/pasta/sandwich and drinking. All five are "hand-to-mouth" motions, so wrist and thigh sensors cannot tell what is being eaten. Kept separate, drinking reaches only F1 0.38–0.47.
- **Random vs subject-wise split** (Random Forest, 364 feat.): 0.896 vs 0.714. Mixing the same people into training and test inflates the score.

### Final model
**15-class Support Vector Machine (Test Macro F1 0.853).** The 14-class setup scores highest, but telling eating apart from drinking matters in real-life applications, so we chose the 15-class task. Within the 15-class task, the Support Vector Machine is selected by its cross-validation score (0.798 vs Random Forest 0.792), not by its test score. Drinking recognition remains weak and is left as future work. The 18- and 14-class results are reported alongside it.

### Answers to the research question
| | Logistic Regression | Support Vector Machine | Random Forest |
|---|---|---|---|
| H1: performance and efficiency | Supported | Supported (prediction time −27%) | Rejected |
| H2: limited data | Supported (+0.061 at 25% data) | No consistent trend | Rejected |

→ The effect of feature selection depends on the model.

## Project Structure
- `data/`: processed datasets (91-feature and 364-feature versions)
- `preprocessing/`: data cleaning, EDA, subject-wise split, 4-sensor fusion
- `models/`: Baseline and fine-tuned models for each algorithm
- `experiments/`: Experiment 1 (feature selection), Experiment 2 (training data size), temporal context + HMM, analyses
- `evaluation/`: result files, figures, figure scripts
- `app/`: real-time activity recognition web app (smartphone sensors)

## How to Run
```bash
pip install -r requirements.txt
python models/baseline_91feat.py        # run every script from the repository root
python models/finetuned_364feat.py
```
- Colab code (`*_colab.py`, `colab_*.py`) is split into cells, marked by the `# ===== 셀 N` comments. Run it cell by cell in Colab.
- Details are in each folder's README.

## Evaluation Metrics
- Macro F1-score (primary), Accuracy
- Training and prediction time
- Confusion matrix, per-class F1

## Dataset
WISDM Smartphone and Smartwatch Activity and Biometrics Dataset (CC BY 4.0)
https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset

## Optional Feature
Real-time activity recognition on a smartphone (5 activities, subject-wise 10-fold accuracy 0.908). See `app/`.
