"""Trains a RandomForestClassifier on data/train.csv and saves model.pkl."""
import joblib
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier

with open("params.yaml") as f:
    params = yaml.safe_load(f)["train"]

train_df = pd.read_csv("data/train.csv")
X_train = train_df.drop(columns=["target"])
y_train = train_df["target"]

model = RandomForestClassifier(
    n_estimators=params["n_estimators"],
    max_depth=params["max_depth"],
    random_state=params["random_state"],
)
model.fit(X_train, y_train)

joblib.dump(model, "model.pkl")
print(f"Trained RandomForestClassifier on {X_train.shape[0]} samples, saved to model.pkl")
