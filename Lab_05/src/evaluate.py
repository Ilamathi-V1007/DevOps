"""Evaluates model.pkl on data/test.csv, writes metrics.json, and exits
with a non-zero status if accuracy is below the params.yaml quality gate.
A non-zero exit here fails the GitHub Actions job, which stops
`deploy_to_huggingface` from ever running (it `needs` this job)."""
import json
import sys

import joblib
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

with open("params.yaml") as f:
    params = yaml.safe_load(f)["evaluate"]

model = joblib.load("model.pkl")
test_df = pd.read_csv("data/test.csv")
X_test = test_df.drop(columns=["target"])
y_test = test_df["target"]

preds = model.predict(X_test)
proba = model.predict_proba(X_test)[:, 1]

metrics = {
    "accuracy": accuracy_score(y_test, preds),
    "precision": precision_score(y_test, preds),
    "recall": recall_score(y_test, preds),
    "f1": f1_score(y_test, preds),
    "roc_auc": roc_auc_score(y_test, proba),
}

with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("Evaluation metrics:")
for k, v in metrics.items():
    print(f"  {k}: {v:.4f}")

min_accuracy = params["min_accuracy"]
if metrics["accuracy"] < min_accuracy:
    print(f"\nFAILED quality gate: accuracy {metrics['accuracy']:.4f} < required {min_accuracy}")
    sys.exit(1)

print(f"\nPassed quality gate: accuracy {metrics['accuracy']:.4f} >= required {min_accuracy}")
