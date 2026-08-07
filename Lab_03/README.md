# 🏠 Lab 3: Boston Housing Regression — MLflow Tracking, DagsHub Integration & Docker Deployment

Hands-on lab covering the full MLOps loop: training regression models, tracking experiments with **MLflow** on a remote **DagsHub** backend, and deploying the best model as a containerized **Flask** web app pushed to **DockerHub**.

---

## 📌 Project Overview

This lab trains and compares three regression models on the Boston Housing dataset, logs every run (parameters, metrics, and model artifacts) to MLflow with DagsHub as the remote tracking server, then packages the best-performing model into a Flask web app and Docker image for deployment.

🔗 **Live DagsHub MLflow Dashboard**: [Ilamathi-V1007/DevOps MLflow Experiments](https://dagshub.com/Ilamathi-V1007/DevOps.mlflow/#/experiments)

🐳 **DockerHub Image**: [ilamathiv/boston-house-predictor](https://hub.docker.com/r/ilamathiv/boston-house-predictor)

Key learning goals:
- Training and comparing multiple regression algorithms on the same dataset.
- Tracking hyperparameters, performance metrics, and model artifacts across runs with MLflow.
- Connecting a GitHub repository to DagsHub for remote experiment tracking.
- Exporting a trained model and serving it behind a REST/web interface.
- Containerizing the app with Docker and publishing the image to DockerHub.

---

## 📁 Repository Structure

```
Lab_03/
├── boston_mlflow_dagshub.ipynb   # Training notebook: 3 regression models, MLflow + DagsHub tracking
├── app.py                        # Flask web app serving predictions from the exported model
├── templates/
│   └── index.html                # Input form for the 13 Boston housing features
├── Dockerfile                    # Container build definition (non-root-friendly, single service)
├── requirements.txt              # Pinned dependencies (must match training environment exactly)
├── model.pkl                     # Exported best-performing model (joblib)
├── feature_names.json            # Ordered list of the 13 input feature names
└── README.md                     # Documentation & setup instructions
```

---

## 📓 Notebook Summary

### `boston_mlflow_dagshub.ipynb` — Model Training & Remote Tracking

- **Dataset**: Boston Housing Price dataset (13 features — CRIM, ZN, INDUS, CHAS, NOX, RM, AGE, DIS, RAD, TAX, PTRATIO, B, LSTAT), with an automatic fallback to `fetch_california_housing()` if the original source is unreachable.
- **Task**: Regression (predicting median housing value).
- **Models evaluated**: Linear Regression, Random Forest Regressor, Gradient Boosting Regressor.
- **Backend store**: DagsHub Remote MLflow Tracking Server.
- **Logged metrics**: RMSE, R².
- **Logged artifacts**: model parameters (`get_params()`), the trained model itself (`mlflow.sklearn.log_model`).
- **Best model export**: the lowest-RMSE model is saved as `model.pkl` alongside `feature_names.json` for downstream serving.

---

## 🚀 Getting Started

### 1. Prerequisites & Environment Setup

Clone the repository:

```bash
git clone https://github.com/Ilamathi-V1007/DevOps.git
cd DevOps/Lab_03
```

Install the required packages:

```bash
pip install mlflow dagshub scikit-learn pandas numpy joblib flask
```

### 2. Run the Training Notebook

Open `boston_mlflow_dagshub.ipynb` in Google Colab (or locally with Jupyter). It will:
1. Prompt for your DagsHub username, repo name, and access token.
2. Load and split the dataset.
3. Train all three models, logging each as a separate MLflow run.
4. Print a comparison table of RMSE/R² across models.
5. Export the best model as `model.pkl` + `feature_names.json`.

---

## 🌐 Remote Tracking with DagsHub

All experiment runs are logged directly to DagsHub instead of a local backend:

```python
import os

os.environ["MLFLOW_TRACKING_USERNAME"] = "<dagshub-username>"
os.environ["MLFLOW_TRACKING_PASSWORD"] = "<dagshub-token>"
os.environ["MLFLOW_TRACKING_URI"] = "https://dagshub.com/Ilamathi-V1007/DevOps.mlflow"

import mlflow
mlflow.set_experiment("boston-housing-regression")

with mlflow.start_run(run_name="RandomForest"):
    mlflow.log_params(model.get_params())
    mlflow.log_metric("rmse", rmse_val)
    mlflow.log_metric("r2", r2_val)
    mlflow.sklearn.log_model(model, artifact_path="model")
```

View all logged runs live at the [DagsHub Experiments tab](https://dagshub.com/Ilamathi-V1007/DevOps.mlflow/#/experiments).

---

## 🖥️ Running the Web App Locally

```bash
pip install -r requirements.txt
python app.py
```

Open `http://localhost:5000`, fill in the 13 feature values, and click **Predict** to get a house price estimate.

A JSON API is also available:

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [0.1, 18, 2.3, 0, 0.5, 6.5, 65, 4.0, 4, 300, 18, 390, 12]}'
```

---

## 🐳 Docker Deployment

Build and run locally:

```bash
docker build -t ilamathiv/boston-house-predictor:latest .
docker run -p 5000:5000 ilamathiv/boston-house-predictor:latest
```

Push to DockerHub:

```bash
docker login
docker push ilamathiv/boston-house-predictor:latest
```

Pull and run from anywhere:

```bash
docker pull ilamathiv/boston-house-predictor:latest
docker run -p 5000:5000 ilamathiv/boston-house-predictor:latest
```

> **Note:** `requirements.txt` pins `scikit-learn`, `numpy`, and `joblib` to the exact versions used during training in Colab. A version mismatch between training and serving environments will cause the model to fail to unpickle — always re-check these versions after retraining.

---

## 🛡️ Notes

- The original Boston Housing dataset source (`lib.stat.cmu.edu`) is occasionally slow/unreachable; the notebook falls back to the California Housing dataset automatically in that case.
- `model.pkl` reflects whichever of the three models had the lowest RMSE at training time — check the notebook output or the DagsHub Experiments tab to see which one that was.
