import numpy as np
from pandas import DataFrame, Series
from sklearn.model_selection import StratifiedGroupKFold


def create_group_splits(
    features: DataFrame,
    labels: Series,
    groups: Series,
    random_state: int = 42,
):
    unique_sessions = np.unique(groups)

    if len(unique_sessions) < 5:
        raise ValueError(
            "At least 5 independent capture sessions are "
            "required for the current train/validation/test split. "
            f"Found: {len(unique_sessions)}"
        )

    outer_splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=random_state,
    )

    train_validation_indices, test_indices = next(
        outer_splitter.split(
            features,
            labels,
            groups,
        )
    )

    validation_splitter = StratifiedGroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=random_state + 1,
    )

    train_relative_indices, validation_relative_indices = next(
        validation_splitter.split(
            features.iloc[train_validation_indices],
            labels.iloc[train_validation_indices],
            groups.iloc[train_validation_indices],
        )
    )

    train_indices = train_validation_indices[train_relative_indices]

    validation_indices = train_validation_indices[validation_relative_indices]

    splits = {
        "train": train_indices,
        "validation": validation_indices,
        "test": test_indices,
    }

    split_groups = {name: set(groups.iloc[indices]) for name, indices in splits.items()}

    if split_groups["train"] & split_groups["validation"]:
        raise RuntimeError("Session leakage in train/validation")

    if split_groups["train"] & split_groups["test"]:
        raise RuntimeError("Session leakage in train/test")

    if split_groups["validation"] & split_groups["test"]:
        raise RuntimeError("Session leakage in validation/test")

    expected_classes = set(np.unique(labels))

    for name, indices in splits.items():
        actual_classes = set(np.unique(labels.iloc[indices]))

        if actual_classes != expected_classes:
            raise ValueError(
                f"{name} split does not contain every class. "
                f"Missing: {expected_classes - actual_classes}. "
                "Collect more sessions with better class coverage."
            )

    return splits
