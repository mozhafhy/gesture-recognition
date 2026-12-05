import pytest

from inference.predictor import GesturePrediction
from inference.smoother import PredictionSmoother


def test_smoother_selects_majority_prediction() -> None:
    smoother = PredictionSmoother(window_size=3)

    smoother.update(GesturePrediction("Metal", 0.8))
    smoother.update(GesturePrediction("Heart", 0.9))

    result = smoother.update(GesturePrediction("Metal", 0.7))

    assert result.label == "Metal"
    assert result.vote_score == pytest.approx(0.75)


def test_smoother_uses_latest_prediction_when_tied() -> None:
    smoother = PredictionSmoother(window_size=2)

    smoother.update(GesturePrediction("Metal", 0.8))

    result = smoother.update(GesturePrediction("Heart", 0.9))

    assert result.label == "Heart"
    assert result.vote_score == pytest.approx(0.9)


def test_smoother_discards_old_predictions() -> None:
    smoother = PredictionSmoother(window_size=2)

    smoother.update(GesturePrediction("Metal", 0.8))
    smoother.update(GesturePrediction("Heart", 0.9))

    result = smoother.update(GesturePrediction("Metal", 0.7))

    assert result.label == "Metal"


def test_reset_clears_prediction_history() -> None:
    smoother = PredictionSmoother(window_size=3)

    smoother.update(GesturePrediction("Metal", 0.8))
    smoother.reset()

    result = smoother.update(GesturePrediction("Heart", 0.9))

    assert result.label == "Heart"
    assert result.vote_score == pytest.approx(0.9)


def test_window_size_must_be_positive() -> None:
    with pytest.raises(ValueError):
        PredictionSmoother(window_size=0)
