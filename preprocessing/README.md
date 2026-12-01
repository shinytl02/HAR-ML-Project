# WISDM Data Preprocessing

## 1. Overview

This folder contains the data preprocessing and exploratory data analysis (EDA) code for our Human Activity Recognition (HAR) project.

**Dataset:** WISDM Smartphone and Smartwatch Activity and Biometrics Dataset

**Current data:** Smartwatch Accelerometer (Watch Accel)

## 2. Dataset Information

| Item | Description |
|---|---|
| Total Samples | 18,211 |
| Features | 91 |
| Subjects | 50 |
| Activity Classes | 18 |
| Task | Multiclass Classification |

## 3. Data Preprocessing

The following steps were performed:

1. Loaded and merged the WISDM ARFF files.
2. Converted activity codes (A–S, excluding N) into activity names.
3. Checked missing values, infinite values, duplicate rows, and constant features.
4. Analyzed activity and subject distributions.
5. Split the dataset by Subject ID to prevent data leakage.
6. Saved the processed datasets as CSV files.

**Data Quality Check**

- Missing Values: 0
- Infinite Values: 0
- Duplicate Rows: 0
- Constant Features: 0

## 4. Train / Validation / Test Split

| Dataset | Samples | Subjects | Classes |
|---|---:|---:|---:|
| Train | 12,384 | 35 | 18 |
| Validation | 2,761 | 7 | 18 |
| Test | 3,066 | 8 | 18 |

- Random State: 42
- Split Method: Subject-based Split
- Subject Overlap: None

## 5. Processed Data Location

Google Drive:

`HAR-ML-Project/01_Dataset/WISDM_Processed/`

Files:

- `X_train.csv`, `y_train.csv`, `subject_train.csv`
- `X_val.csv`, `y_val.csv`, `subject_val.csv`
- `X_test.csv`, `y_test.csv`, `subject_test.csv`
- `split_info.json`

## 6. Important Notes

- All team members must use the same data splits for fair model comparison.
- The current dataset contains smartwatch accelerometer features only.
- Standardization and feature selection have not been applied to the shared feature data.
- Fit preprocessing transformations using training data only.
- Use validation data for model selection and hyperparameter tuning.
- Reserve test data for final evaluation.

## 7. Notebook

`Data_preprocessing.ipynb`

The notebook can be executed in Google Colab after connecting the shared Google Drive folder.

## 8. 4-Sensor Fusion (added)

`sensor_fusion/` extends the shared 91-feature data to 364 features.

| Item | Description |
|---|---|
| Sensors | Watch accelerometer, watch gyroscope, phone accelerometer, phone gyroscope |
| Alignment | ARFF windows aligned by (subject, activity, index within activity) with proportional mapping |
| Data issue | Phone-accelerometer ARFF files of subjects 1611, 1612, 1613, 1615, 1616, 1617 are byte-identical to subject 1610 → set to NaN to prevent leakage |
| Missing rows | Imputed with training-set medians inside each model pipeline |
| Output | `data/WISDM_Processed_AllSensors/` (same rows, labels and split as `WISDM_Processed`) |

- `exp7_all_sensors.ipynb`: builds the 364-feature dataset (Colab)
- `exp6_accel_gyro.ipynb`: intermediate step (watch accelerometer + gyroscope, 182 features)
- `parse.py`, `merge.py`, `merge_all.py`: local reference implementation of the same alignment
