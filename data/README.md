# Data

Processed versions of the WISDM Smartphone and Smartwatch Activity and Biometrics Dataset (UCI, CC BY 4.0).
Original: https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset

| Folder | Features | Description |
|---|---|---|
| `WISDM_Processed/` | 91 | Smartwatch accelerometer only. Shared team split, created by `preprocessing/Data_preprocessing.ipynb` |
| `WISDM_Processed_AllSensors/` | 364 | 4 sensors (watch/phone × accelerometer/gyroscope), created by `preprocessing/sensor_fusion/exp7_all_sensors.ipynb` |

- Both folders use the same rows, labels and split: Train 12,384 / Val 2,761 / Test 3,066 windows (35 / 7 / 8 subjects).
- The first 91 columns of `WISDM_Processed_AllSensors` are identical to `WISDM_Processed`.
- Column prefixes in `WISDM_Processed_AllSensors`: none = watch accelerometer, `G_` = watch gyroscope, `PA_` = phone accelerometer, `PG_` = phone gyroscope.
- Phone-accelerometer features of subjects 1611, 1612, 1613, 1615, 1616 and 1617 are left as NaN: their original ARFF files are byte-identical copies of subject 1610's file. Impute them with statistics fitted on the training data.

Files in each folder: `X_{train,val,test}.csv`, `y_{train,val,test}.csv` (column `activity`), `subject_{train,val,test}.csv` (column `subject_id`).
