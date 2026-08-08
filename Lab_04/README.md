# 🧠 Lab 4: Dual ML Model MLOps Microservice — FastAPI + Docker

End-to-end MLOps deployment of two independent machine learning models — a **regression** model and a **classification** model — served together behind a single, security-conscious **FastAPI** microservice, containerized with **Docker**, and published to **DockerHub**.

---

## 📌 Project Overview

This lab extends the Lab 3 workflow (train → track → deploy) into a dual-model production-style API. Instead of one model behind a simple form, it serves two unrelated ML tasks from one service, with request/response validation, health checks, and a hardened container.

- **Regression task**: predicts diabetes disease progression from 10 clinical features (`sklearn.datasets.load_diabetes`).
- **Classification task**: predicts Titanic passenger survival from 7 demographic/travel features.
- **Model**: `RandomForestRegressor` and `RandomForestClassifier` for both tasks.
- **Serving framework**: FastAPI with Pydantic v2 schemas and auto-generated Swagger docs.

🔗 **DagsHub MLflow Dashboard**: [Ilamathi-V1007/DevOps MLflow Experiments](https://dagshub.com/Ilamathi-V1007/DevOps.mlflow/#/experiments)

🐳 **DockerHub Image**: [ilamathiv/lab4-mlops-api](https://hub.docker.com/r/ilamathiv/lab4-mlops-api)

---

## 📁 Repository Structure

```
Lab_04/
├── lab4_dual_model_mlops.ipynb     # Training notebook: trains + logs both models to MLflow/DagsHub
├── app/
│   ├── __init__.py
│   ├── main.py                     # FastAPI app: routes, CORS, startup
│   ├── schemas.py                  # Pydantic v2 request/response models
│   └── predictor.py                # Thread-safe model loader & prediction logic
├── Dockerfile                      # Non-root user, HEALTHCHECK, layered build
├── docker-compose.yml              # Single-service compose definition
├── .dockerignore
├── requirements.txt                # Pinned to match the training environment exactly
├── regression_model.pkl            # Exported RandomForestRegressor (diabetes)
├── classification_model.pkl        # Exported RandomForestClassifier (titanic)
├── regression_features.json        # Ordered feature list for the regression model
├── classification_features.json    # Feature list + category encodings for classification
└── README.md
```

---

## 🧪 Models & Metrics

| Task | Dataset | Model | Metrics Logged |
|---|---|---|---|
| Regression | Diabetes (sklearn built-in) | RandomForestRegressor | MAE, MSE, RMSE, R² |
| Classification | Titanic | RandomForestClassifier | Accuracy, Precision, Recall, F1, ROC-AUC |

Exact metric values are logged per-run and viewable on the [DagsHub Experiments tab](https://dagshub.com/Ilamathi-V1007/DevOps.mlflow/#/experiments) under the `lab4-diabetes-regression` and `lab4-titanic-classification` experiments.

---

## 🚀 Getting Started

### 1. Clone & install

```bash
git clone https://github.com/Ilamathi-V1007/DevOps.git
cd DevOps/Lab_04
pip install -r requirements.txt
```

> **Version pinning matters**: `scikit-learn`, `numpy`, and `joblib` in `requirements.txt` must exactly match the versions used to train the models in Colab, or the pickled models will fail to load (a `BitGenerator`/pickle incompatibility error). The training notebook prints these versions in its final cell.

### 2. Run the training notebook (optional — models are already exported)

Open `lab4_dual_model_mlops.ipynb` in Colab. It will:
1. Authenticate to DagsHub via access token.
2. Load and preprocess both datasets.
3. Train and log both models as separate MLflow runs/experiments.
4. Export `regression_model.pkl`, `classification_model.pkl`, and their feature metadata files.

### 3. Run the API locally

```bash
uvicorn app.main:app --reload
```

Open **http://localhost:8000/docs** for interactive Swagger UI.

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Root health message |
| `GET` | `/health` | Service + model-load status |
| `POST` | `/predict/regression` | Diabetes progression prediction |
| `POST` | `/predict/classification` | Titanic survival prediction |
| `GET` | `/docs` | Swagger UI |

### Example: Regression request

```bash
curl -X POST http://localhost:8000/predict/regression \
  -H "Content-Type: application/json" \
  -d '{"age": 0.03, "sex": 0.05, "bmi": 0.06, "bp": 0.02, "s1": -0.04, "s2": -0.03, "s3": -0.02, "s4": -0.01, "s5": 0.02, "s6": 0.02}'
```

### Example: Classification request

```bash
curl -X POST http://localhost:8000/predict/classification \
  -H "Content-Type: application/json" \
  -d '{"Pclass": 1, "Sex": "female", "Age": 29, "SibSp": 0, "Parch": 0, "Fare": 100, "Embarked": "S"}'
```

---

## 🛡️ Security & Reliability Hardening

- **Non-root container user** — the Docker image creates and runs as `appuser` rather than root.
- **HEALTHCHECK** — Docker (and `docker-compose`) periodically hits `/health` to detect a hung or broken container.
- **Thread-safe predictor** — a single lock guards both models during inference so concurrent requests can't race.
- **Input validation** — Pydantic v2 enforces types and ranges (e.g. `Pclass` must be 1–3, `Age` must be 0–120) before a request ever reaches the model.
- **CORS enabled** — allows the API to be called from a separate frontend.
- **.dockerignore** — keeps the build context lean (excludes notebooks, caches, venvs).

---

## 🐳 Docker Deployment

Build and run:

```bash
docker build -t ilamathiv/lab4-mlops-api:latest .
docker run -d -p 8000:8000 --name lab4_mlops_api ilamathiv/lab4-mlops-api:latest
```

Or via Compose:

```bash
docker compose up --build
```

Push to DockerHub:

```bash
docker login
docker push ilamathiv/lab4-mlops-api:latest
```

Pull and run from anywhere:

```bash
docker pull ilamathiv/lab4-mlops-api:latest
docker run -d -p 8000:8000 --name lab4_mlops_api ilamathiv/lab4-mlops-api:latest
```

Then verify at `http://localhost:8000/docs`.

---

## 📝 Notes

- Titanic data is pulled at training time from a public CSV mirror; no internet access is required at inference time — the trained model and encodings are fully baked into the image.
- If retraining with new data, re-run the version-check cell in the notebook and update `requirements.txt` before rebuilding the Docker image.
