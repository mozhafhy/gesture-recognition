import csv

import numpy as np
import pytest

from collector.dataset_writer import DatasetWriter


@pytest.fixture
def feature_names():
    return [f"feature_{index}" for index in range(130)]


@pytest.fixture
def writer(tmp_path, feature_names):
    return DatasetWriter(
        file_path=tmp_path / "gestures.csv",
        feature_names=feature_names,
    )


def test_writer_creates_csv(writer):
    assert writer.file_path.exists()

    with writer.file_path.open(
        newline="",
        encoding="utf-8",
    ) as file:
        header = next(csv.reader(file))

    assert len(header) == 134
    assert header[:4] == [
        "timestamp",
        "session_id",
        "sample_id",
        "gesture",
    ]


def test_writer_appends_sample(writer):
    features = np.zeros(130, dtype=np.float32)

    sample_id = writer.append_sample(
        "heart_hands",
        features,
    )

    assert sample_id == 1
    assert writer.get_sample_count("heart_hands") == 1


def test_writer_increments_sample_id(writer):
    features = np.zeros(130, dtype=np.float32)

    first_id = writer.append_sample("metal", features)
    second_id = writer.append_sample("metal", features)

    assert first_id == 1
    assert second_id == 2


def test_writer_maintains_independent_sample_ids(writer):
    features = np.zeros(130, dtype=np.float32)

    writer.append_sample("metal", features)
    writer.append_sample("heart_hands", features)
    writer.append_sample("metal", features)

    assert writer.get_sample_count("metal") == 2
    assert writer.get_sample_count("heart_hands") == 1


def test_writer_reloads_existing_samples(
    tmp_path,
    feature_names,
):
    file_path = tmp_path / "gestures.csv"

    first_writer = DatasetWriter(
        file_path,
        feature_names,
    )

    features = np.ones(130, dtype=np.float32)

    first_writer.append_sample("metal", features)

    second_writer = DatasetWriter(
        file_path,
        feature_names,
    )

    assert second_writer.get_sample_count("metal") == 1

    sample_id = second_writer.append_sample(
        "metal",
        features,
    )

    assert sample_id == 2


def test_writer_rejects_wrong_feature_count(writer):
    features = np.zeros(126, dtype=np.float32)

    with pytest.raises(ValueError):
        writer.append_sample("metal", features)


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf],
)
def test_writer_rejects_non_finite_features(
    writer,
    invalid_value,
):
    features = np.zeros(130, dtype=np.float32)
    features[0] = invalid_value

    with pytest.raises(ValueError):
        writer.append_sample("metal", features)


def test_writer_rejects_incompatible_schema(
    tmp_path,
    feature_names,
):
    file_path = tmp_path / "gestures.csv"

    file_path.write_text(
        "timestamp,session_id,sample_id,gesture,old_feature\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        DatasetWriter(file_path, feature_names)


def test_writer_generates_session_id(tmp_path, feature_names):
    first = DatasetWriter(
        tmp_path / "first.csv",
        feature_names,
    )

    second = DatasetWriter(
        tmp_path / "second.csv",
        feature_names,
    )

    assert first.session_id != second.session_id
