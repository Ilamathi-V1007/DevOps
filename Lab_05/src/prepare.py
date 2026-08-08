"""Loads the breast cancer classification dataset, splits it, and saves
train/test CSVs to data/ for the training and evaluation stages."""
import os

import pandas as pd
import yaml
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

with open("params.yaml") as f:
    params = yaml.safe_load(f)["prepare"]

os.makedirs("data", exist_ok=True)

data = load_breast_cancer(as_frame=True)
df = data.frame  # features + target column named "target"

train_df, test_df = train_test_split(
    df,
    test_size=params["test_size"],
    random_state=params["random_state"],
    stratify=df["target"],
)

train_df.to_csv("data/train.csv", index=False)
test_df.to_csv("data/test.csv", index=False)

print(f"Prepared data: train={train_df.shape}, test={test_df.shape}")
