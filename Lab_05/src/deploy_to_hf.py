"""Pushes model.pkl, metrics.json, and a generated model card to the
Hugging Face Hub repo specified by the HF_REPO_ID env var, authenticating
with the HF_TOKEN env var. Creates the repo on first run if it doesn't exist."""
import json
import os

from huggingface_hub import HfApi, create_repo

HF_TOKEN = os.environ["HF_TOKEN"]
HF_REPO_ID = os.environ["HF_REPO_ID"]

api = HfApi(token=HF_TOKEN)

create_repo(repo_id=HF_REPO_ID, token=HF_TOKEN, repo_type="model", exist_ok=True)

with open("metrics.json") as f:
    metrics = json.load(f)

model_card = f"""---
tags:
  - sklearn
  - random-forest
  - classification
  - breast-cancer
---

# Breast Cancer Classifier (RandomForest)

Trained automatically via GitHub Actions CI/CD. Deployed only when the
evaluation accuracy meets the quality gate defined in `params.yaml`.

## Metrics

| Metric | Value |
|---|---|
| Accuracy | {metrics['accuracy']:.4f} |
| Precision | {metrics['precision']:.4f} |
| Recall | {metrics['recall']:.4f} |
| F1 | {metrics['f1']:.4f} |
| ROC-AUC | {metrics['roc_auc']:.4f} |

## Usage

```python
import joblib
from huggingface_hub import hf_hub_download

path = hf_hub_download(repo_id="{HF_REPO_ID}", filename="model.pkl")
model = joblib.load(path)
predictions = model.predict(X)
```
"""

with open("README_model_card.md", "w") as f:
    f.write(model_card)

api.upload_file(
    path_or_fileobj="model.pkl",
    path_in_repo="model.pkl",
    repo_id=HF_REPO_ID,
    repo_type="model",
)
api.upload_file(
    path_or_fileobj="metrics.json",
    path_in_repo="metrics.json",
    repo_id=HF_REPO_ID,
    repo_type="model",
)
api.upload_file(
    path_or_fileobj="README_model_card.md",
    path_in_repo="README.md",
    repo_id=HF_REPO_ID,
    repo_type="model",
)

print(f"Deployed to https://huggingface.co/{HF_REPO_ID}")
