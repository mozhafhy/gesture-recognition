from pathlib import Path

import numpy as np
import pandas as pd

METADATA_COLUMNS = [
    "timestamp",
    "session_id",
    "sample_id",
    "gesture",
]

EXPECTED_FEATURE_COUNT = 130


class DatasetError(ValueError):
    pass


def load_dataset(
    file_path: Path,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    dataframe = pd.read_csv(file_path)

    missing_columns = [
        column for column in METADATA_COLUMNS if column not in dataframe.columns
    ]

    if missing_columns:
        raise DatasetError(f"Missing metadata columns: {missing_columns}")

    feature_columns = [
        column for column in dataframe.columns if column not in METADATA_COLUMNS
    ]

    if len(feature_columns) != EXPECTED_FEATURE_COUNT:
        raise DatasetError(
            f"Expected {EXPECTED_FEATURE_COUNT} features, "
            f"received {len(feature_columns)}"
        )

    if dataframe.empty:
        raise DatasetError("Dataset is empty")

    if dataframe[METADATA_COLUMNS].isnull().any().any():
        raise DatasetError("Metadata contains missing values")

    if dataframe["gesture"].nunique() < 2:
        raise DatasetError("At least two gesture classes are required")

    features = dataframe[feature_columns].apply(
        pd.to_numeric,
        errors="coerce",
    )

    if features.isnull().any().any():
        raise DatasetError("Features contain missing or non-numeric values")

    values = features.to_numpy(dtype=np.float32)

    if not np.isfinite(values).all():
        raise DatasetError("Features contain NaN or infinity")

    labels = dataframe["gesture"].astype(str)
    groups = dataframe["session_id"].astype(str)

    return features, labels, groups
