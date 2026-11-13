
from pathlib import Path
import pandas as pd

def load_data(data_dir):
    data_dir = Path(data_dir)

    datasets = {}

    for split in ["train", "val", "test"]:
        X = pd.read_csv(data_dir / f"X_{split}.csv")
        y = pd.read_csv(data_dir / f"y_{split}.csv")["activity"]

        assert len(X) == len(y)
        assert X.shape[1] == 91
        assert y.nunique() == 18

        datasets[split] = (X, y)

    return datasets


# Example usage
# datasets = load_data("path/to/WISDM_Processed")
# X_train, y_train = datasets["train"]
# X_val, y_val = datasets["val"]
# X_test, y_test = datasets["test"]
