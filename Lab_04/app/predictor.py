import json
import os
import threading

import joblib
import numpy as np

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Predictor:
    """Loads both models once at startup and serves predictions behind a lock,
    so concurrent requests can't race on the underlying sklearn estimators."""

    def __init__(self):
        self._lock = threading.Lock()

        self.regression_model = joblib.load(os.path.join(_BASE_DIR, "regression_model.pkl"))
        self.classification_model = joblib.load(os.path.join(_BASE_DIR, "classification_model.pkl"))

        with open(os.path.join(_BASE_DIR, "regression_features.json")) as f:
            self.regression_features = json.load(f)

        with open(os.path.join(_BASE_DIR, "classification_features.json")) as f:
            clf_meta = json.load(f)
            self.classification_features = clf_meta["features"]
            self.sex_map = clf_meta["sex_map"]
            self.embarked_map = clf_meta["embarked_map"]

    def predict_regression(self, payload: dict) -> float:
        values = [payload[name] for name in self.regression_features]
        X = np.array(values).reshape(1, -1)
        with self._lock:
            pred = self.regression_model.predict(X)[0]
        return float(pred)

    def predict_classification(self, payload: dict) -> tuple[bool, float]:
        row = {
            "Pclass": payload["Pclass"],
            "Sex": self.sex_map.get(payload["Sex"].lower()),
            "Age": payload["Age"],
            "SibSp": payload["SibSp"],
            "Parch": payload["Parch"],
            "Fare": payload["Fare"],
            "Embarked": self.embarked_map.get(payload["Embarked"].upper()),
        }

        if row["Sex"] is None:
            raise ValueError("Sex must be 'male' or 'female'")
        if row["Embarked"] is None:
            raise ValueError("Embarked must be 'S', 'C', or 'Q'")

        values = [row[name] for name in self.classification_features]
        X = np.array(values).reshape(1, -1)

        with self._lock:
            pred = self.classification_model.predict(X)[0]
            proba = self.classification_model.predict_proba(X)[0][1]

        return bool(pred), float(proba)
