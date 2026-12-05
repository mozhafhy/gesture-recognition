import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_model(
    model,
    features,
    labels,
    output_dir: Path,
    model_name: str,
) -> dict:
    predictions = model.predict(features)

    metrics = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_precision": float(
            precision_score(
                labels,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_recall": float(
            recall_score(
                labels,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_f1": float(
            f1_score(
                labels,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "classification_report": classification_report(
            labels,
            predictions,
            output_dict=True,
            zero_division=0,
        ),
    }

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = output_dir / f"{model_name}_report.json"

    report_path.write_text(
        json.dumps(metrics, indent=4),
        encoding="utf-8",
    )

    matrix = confusion_matrix(
        labels,
        predictions,
        labels=model.classes_,
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=model.classes_,
    )

    figure, axis = plt.subplots(figsize=(9, 7))

    display.plot(
        ax=axis,
        cmap="Blues",
        xticks_rotation=45,
        colorbar=False,
    )

    axis.set_title(f"{model_name} Confusion Matrix")
    figure.tight_layout()

    figure.savefig(
        output_dir / f"{model_name}_confusion_matrix.png",
        dpi=150,
    )

    plt.close(figure)

    return metrics
