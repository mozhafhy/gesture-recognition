import csv
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar
from uuid import uuid4

import numpy as np


class DatasetWriter:
    METADATA_COLUMNS: ClassVar = [
        "timestamp",
        "session_id",
        "sample_id",
        "gesture",
    ]

    def __init__(
        self,
        file_path: Path,
        feature_names: list[str],
    ) -> None:
        self.file_path = Path(file_path)
        self.feature_names = feature_names
        self.columns = self.METADATA_COLUMNS + feature_names

        if len(feature_names) != 130:
            raise ValueError(f"Expected 130 features, got {len(feature_names)}")

        if len(set(self.columns)) != len(self.columns):
            raise ValueError("Duplicate CSV column names detected")

        self.file_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.session_id = str(uuid4())
        self._sample_counts: dict[str, int] = {}

        self._initialize_file()
        self._load_sample_counts()

    def _initialize_file(self) -> None:
        if not self.file_path.exists() or self.file_path.stat().st_size == 0:
            with self.file_path.open(
                "w",
                newline="",
                encoding="utf-8",
            ) as file:
                writer = csv.writer(file)
                writer.writerow(self.columns)

            return

        with self.file_path.open(
            "r",
            newline="",
            encoding="utf-8",
        ) as file:
            reader = csv.reader(file)
            existing_columns = next(reader, [])

        if existing_columns != self.columns:
            raise ValueError(
                "Existing CSV schema does not match the current "
                "feature schema. Use a new dataset file or migrate "
                "the existing dataset."
            )

    def _load_sample_counts(self) -> None:
        with self.file_path.open(
            "r",
            newline="",
            encoding="utf-8",
        ) as file:
            reader = csv.DictReader(file)

            for row in reader:
                gesture = row["gesture"]

                self._sample_counts[gesture] = self._sample_counts.get(gesture, 0) + 1

    def get_sample_count(self, gesture: str) -> int:
        return self._sample_counts.get(gesture, 0)

    def append_sample(
        self,
        gesture: str,
        features: np.ndarray,
    ) -> int:
        features = np.asarray(
            features,
            dtype=np.float32,
        ).reshape(-1)

        if len(features) != len(self.feature_names):
            raise ValueError(
                f"Expected {len(self.feature_names)} features, got {len(features)}"
            )

        if not np.isfinite(features).all():
            raise ValueError("Feature vector contains NaN or infinity")

        sample_id = self.get_sample_count(gesture) + 1

        row = {
            "timestamp": datetime.now(UTC).isoformat(),
            "session_id": self.session_id,
            "sample_id": sample_id,
            "gesture": gesture,
        }

        row.update(
            {
                name: float(value)
                for name, value in zip(
                    self.feature_names,
                    features,
                )
            }
        )

        with self.file_path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=self.columns,
            )
            writer.writerow(row)

        self._sample_counts[gesture] = sample_id

        return sample_id
