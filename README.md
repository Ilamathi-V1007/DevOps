# DevOps — MLOps Lab Series

A progressive series of MLOps labs covering the full lifecycle: training and comparing models, remote experiment tracking, containerized deployment, dual-model microservices, and automated CI/CD to a model registry.

| Lab | Focus | Stack |
|---|---|---|
| [Lab_01](./Lab_01) | Linux fundamentals & shell scripting | Bash, CLI tools |
| [Lab_02](./Lab_02) | DVC pipeline for California Housing regression | DVC, scikit-learn |
| [Lab_03](./Lab_03) | Experiment tracking + deployment | MLflow, DagsHub, Flask, Docker |
| [Lab_04](./Lab_04) | Dual-model microservice | FastAPI, Pydantic v2, Docker |
| [Lab_05](./Lab_05) | CI/CD automation | GitHub Actions, Hugging Face Hub |

---

## 🐧 Lab_01 — Linux Fundamentals & Shell Scripting

Practical exercises in Linux command-line usage and basic shell automation.

- **`script.sh`**: reads an environment variable (`$COURSE_NAME`), reports the current user (`whoami`), prints the working directory (`pwd`), and formats the current date/time.
- **`students.txt`**: sample dataset used to practice text-processing tools — `grep` for filtering, `cut` for field extraction, `awk` for pattern-based processing, and `sort` for ordering records.

📄 [Lab_01 files](./Lab_01)

---

## 🔄 Lab_02 — DVC-Based ML Pipeline for California Housing Regression

A reproducible, multi-stage machine learning pipeline orchestrated with **DVC** (Data Version Control), covering the California Housing price regression task end to end.

- **Pipeline stages** (defined in `dvc.yaml`), run in order:
  1. **`data_ingestion`** — loads the raw housing dataset (`src/data_ingestion.py`)
  2. **`data_preprocessing`** — cleans and scales features (`src/data_preprocessing.py`)
  3. **`feature_engineering`** — derives additional features (`src/feature_engineering.py`)
  4. **`model_building`** — trains the regression model (`src/model_building.py`)
  5. **`model_evaluation`** — computes metrics and writes `metrics.json` (`src/model_evaluation.py`)
- **Reproducibility**: hyperparameters and stage settings live in `params.yaml`; `dvc.lock` caches stage outputs so unchanged stages don't re-run.

📄 [Lab_02 files](./Lab_02)

---

## 📓 Lab_03 — MLflow Experiment Tracking, DagsHub Integration & Docker Deployment

Trains three regression models on the Boston Housing dataset, tracks every run (params, metrics, model artifacts) on a remote MLflow server hosted by DagsHub, then serves the best model through a Flask web app packaged into a Docker image and pushed to DockerHub.

- **Models**: Linear Regression, Random Forest Regressor, Gradient Boosting Regressor
- **Tracking**: MLflow → DagsHub remote backend
- **Serving**: Flask (HTML form + `/predict` JSON API)
- **Deployment**: Docker → DockerHub (`ilamathiv/boston-house-predictor`)

🔗 [DagsHub Experiments](https://dagshub.com/Ilamathi-V1007/DevOps.mlflow/#/experiments) · 🐳 [DockerHub Image](https://hub.docker.com/r/ilamathiv/boston-house-predictor) · 📄 [Lab_03 README](./Lab_03/README.md)

---

## 🧠 Lab_04 — Dual ML Model Microservice (FastAPI + Docker)

Extends Lab_03 into a production-style API serving two independent models from one hardened container: a regression task and a classification task, with request validation and health checks.

- **Regression**: Diabetes disease progression (`RandomForestRegressor`)
- **Classification**: Titanic survival (`RandomForestClassifier`)
- **Serving**: FastAPI with Pydantic v2 schemas, Swagger UI at `/docs`
- **Hardening**: non-root container user, `HEALTHCHECK`, thread-safe predictor, CORS

🐳 [DockerHub Image](https://hub.docker.com/r/ilamathiv/lab4-mlops-api) · 📄 [Lab_04 README](./Lab_04/README.md)

---

## 🔄 Lab_05 — MLOps CI/CD (GitHub Actions + Hugging Face Hub)

Automates the full train → evaluate → deploy loop as a GitHub Actions pipeline. Every push to `main` runs sanity tests, trains a classifier, evaluates it against an accuracy threshold, and — only if it clears the bar — deploys the model to Hugging Face Hub automatically.

- **Dataset / Model**: Breast Cancer Wisconsin, `RandomForestClassifier`
- **Pipeline**: `test` → `train_and_evaluate` (quality gate) → `deploy_to_huggingface`
- **Config-driven**: all hyperparameters and the accuracy threshold live in `params.yaml`
- **Deploy target**: Hugging Face Hub model repo

🔗 [Hugging Face Model](https://huggingface.co/IlamathiV) · 📄 [Lab_05 README](./Lab_05/README.md)

---

## 🛠️ General Notes

- GitHub Actions workflow files must live at the repo root (`.github/workflows/`), not inside an individual lab folder — Lab_05's workflow uses `working-directory: Lab_05` to run pipeline scripts from its subfolder while keeping the workflow file itself at the root.
