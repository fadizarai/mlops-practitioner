import pickle
import time
from functools import wraps
from typing import Any

from prodml.config import settings


def timed(func):
    """Decorator: logs how long the wrapped function took to run."""

    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed_ms = (time.perf_counter() - start) * 1000
        print(f"{func.__name__} took {elapsed_ms:.2f}ms")
        return result

    return wrapper


class DurationPredictor:
    def __init__(self) -> None:
        self.dv = None
        self.model = None

    def load(self, path: str | None = None) -> "DurationPredictor":
        """Load the fitted vectorizer and model from disk."""
        path = path or settings.model_path
        with open(path, "rb") as f_in:
            self.dv, self.model = pickle.load(f_in)
        return self

    @timed
    def predict_one(self, features: dict[str, Any]) -> float:
        """Predict duration for a single trip's features."""
        X = self.dv.transform([features])
        pred = self.model.predict(X)
        return float(pred[0])

    def predict_batch(self, features_list: list[dict[str, Any]]) -> list[float]:
        """Predict duration for a list of trips."""
        X = self.dv.transform(features_list)
        preds = self.model.predict(X)
        return preds.tolist()
