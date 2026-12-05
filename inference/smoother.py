from collections import Counter, deque
from dataclasses import dataclass

from inference.predictor import GesturePrediction


@dataclass(frozen=True)
class SmoothedPrediction:
    label: str
    vote_score: float


class PredictionSmoother:
    def __init__(self, window_size: int = 7) -> None:
        if window_size < 1:
            raise ValueError("window_size harus minimal 1.")

        self.predictions: deque[GesturePrediction] = deque(maxlen=window_size)

    def update(
        self,
        prediction: GesturePrediction,
    ) -> SmoothedPrediction:
        self.predictions.append(prediction)

        label_counts = Counter(item.label for item in self.predictions)

        highest_count = max(label_counts.values())

        candidate_labels = {
            label for label, count in label_counts.items() if count == highest_count
        }

        selected_prediction = next(
            item
            for item in reversed(self.predictions)
            if item.label in candidate_labels
        )

        selected_scores = [
            item.vote_score
            for item in self.predictions
            if item.label == selected_prediction.label
        ]

        average_score = sum(selected_scores) / len(selected_scores)

        return SmoothedPrediction(
            label=selected_prediction.label,
            vote_score=average_score,
        )

    def reset(self) -> None:
        self.predictions.clear()
