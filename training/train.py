import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from training.dataset import load_dataset
from training.evaluate import evaluate_model
from training.models import create_models
from training.split import create_group_splits

ROOT_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = ROOT_DIR / "raw" / "gestures.csv"
OUTPUT_DIR = ROOT_DIR / "models" / "trained"


def select_data(
    features: pd.DataFrame,
    labels: pd.Series,
    indices: np.typing.NDArray,
):
    return (
        features.iloc[indices],
        labels.iloc[indices],
    )


def train():
    features, labels, groups = load_dataset(DATASET_PATH)

    print("\nDataset summary")
    print("------------------------------")
    print(f"Samples: {len(features)}")
    print(f"Features: {features.shape[1]}")
    print(f"Classes: {labels.nunique()}")
    print(f"Sessions: {groups.nunique()}")

    print("\nClass distribution:")
    print(labels.value_counts().sort_index())

    splits = create_group_splits(
        features,
        labels,
        groups,
    )

    train_x, train_y = select_data(
        features,
        labels,
        splits["train"],
    )

    validation_x, validation_y = select_data(
        features,
        labels,
        splits["validation"],
    )

    test_x, test_y = select_data(
        features,
        labels,
        splits["test"],
    )

    print("\nSplit summary")
    print("------------------------------")

    for name, indices in splits.items():
        print(
            f"{name}: {len(indices)} samples, {groups.iloc[indices].nunique()} sessions"
        )

    models = create_models()
    results = {}
    trained_models = {}

    print("\nTraining models")
    print("------------------------------")

    for model_name, model in models.items():
        print(f"\nTraining {model_name}...")

        model.fit(train_x, train_y)

        metrics = evaluate_model(
            model,
            validation_x,
            validation_y,
            OUTPUT_DIR / "validation",
            model_name,
        )

        trained_models[model_name] = model
        results[model_name] = metrics

        print(f"Accuracy: {metrics['accuracy']:.4f}")

        print(f"Macro F1: {metrics['macro_f1']:.4f}")

    best_model_name = max(
        results,
        key=lambda name: results[name]["macro_f1"],
    )

    best_model = trained_models[best_model_name]

    print("\nSelected model")
    print("------------------------------")
    print(best_model_name)

    test_metrics = evaluate_model(
        best_model,
        test_x,
        test_y,
        OUTPUT_DIR / "test",
        best_model_name,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_path = OUTPUT_DIR / "gesture_classifier.joblib"

    joblib.dump(
        best_model,
        model_path,
    )

    feature_columns = features.columns.tolist()

    metadata = {
        "model_name": best_model_name,
        "created_at": datetime.now(UTC).isoformat(),
        "feature_count": len(feature_columns),
        "feature_columns": feature_columns,
        "classes": best_model.classes_.tolist(),
        "training_samples": len(train_x),
        "validation_samples": len(validation_x),
        "test_samples": len(test_x),
        "training_sessions": sorted(groups.iloc[splits["train"]].unique().tolist()),
        "validation_sessions": sorted(
            groups.iloc[splits["validation"]].unique().tolist()
        ),
        "test_sessions": sorted(groups.iloc[splits["test"]].unique().tolist()),
        "validation_metrics": results[best_model_name],
        "test_metrics": test_metrics,
    }

    metadata_path = OUTPUT_DIR / "metadata.json"

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=4,
            default=str,
        ),
        encoding="utf-8",
    )

    print("\nFinal test performance")
    print("------------------------------")
    print(f"Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Macro F1: {test_metrics['macro_f1']:.4f}")
    print(f"Macro Precision: {test_metrics['macro_precision']:.4f}")
    print(f"Macro Recall: {test_metrics['macro_recall']:.4f}")

    print("\nSaved artifacts")
    print("------------------------------")
    print(model_path)
    print(metadata_path)


if __name__ == "__main__":
    train()
