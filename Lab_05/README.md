# 🔄 Lab 5: MLOps CI/CD — GitHub Actions + Hugging Face Hub

Every push to `main` trains a model, evaluates it, and — only if it passes an accuracy threshold — deploys it to Hugging Face Hub automatically.

---

## 📌 Project Overview

This lab automates the full train → evaluate → deploy loop as a **GitHub Actions** pipeline. A `RandomForestClassifier` is trained on the Breast Cancer Wisconsin dataset; if its test accuracy clears the threshold defined in `params.yaml`, the pipeline automatically pushes the model to a Hugging Face Hub model repo. If it doesn't clear the bar, deployment simply never happens — no manual gatekeeping required.

🔗 **Live model (once deployed)**: `https://huggingface.co/<your-hf-username>/<your-model-name>`

---

## 🔀 How It Works

```
push/PR to GitHub
        │
        ▼
  ┌──────┐
  │ test │   pytest sanity checks
  └──┬───┘
     ▼
  ┌──────────────────────┐
  │ train_and_evaluate    │  prepare → train → evaluate
  └──────┬────────────────┘  ← fails here if accuracy < params.yaml threshold
         ▼
  ┌─────────────────────────┐
  │ deploy_to_huggingface    │  only on push to main, only if gate passed
  └─────────────────────────┘  re-trains + pushes model to your HF repo
```

Three sequential jobs, each gating the next:
1. **`test`** — runs `pytest` sanity checks (config validity, data loading, no manual training yet).
2. **`train_and_evaluate`** — runs the actual pipeline (`prepare.py` → `train.py` → `evaluate.py`). `evaluate.py` exits non-zero if accuracy falls below `params.yaml`'s `min_accuracy`, which fails this job and blocks the next one.
3. **`deploy_to_huggingface`** — only runs on a push to `main` (not on PRs) and only if `train_and_evaluate` succeeded. Re-trains (for a clean, reproducible artifact) and pushes `model.pkl`, `metrics.json`, and a generated model card to Hugging Face Hub.

---

## 📁 Repository Structure

```
Lab_05/
├── .github/
│   └── workflows/
│       └── mlops-pipeline.yml   # The 3-job CI/CD pipeline
├── src/
│   ├── prepare.py               # Load + split the dataset
│   ├── train.py                 # Train RandomForestClassifier
│   ├── evaluate.py              # Compute metrics + enforce the quality gate
│   └── deploy_to_hf.py          # Push model + metrics + model card to HF Hub
├── tests/
│   └── test_sanity.py           # Pre-training pytest checks
├── params.yaml                  # Central config: split, hyperparams, accuracy threshold
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🧪 Model & Dataset

- **Dataset**: Breast Cancer Wisconsin (built into scikit-learn, `load_breast_cancer`) — 30 features, binary malignant/benign target.
- **Model**: `RandomForestClassifier`.
- **Metrics logged**: accuracy, precision, recall, F1, ROC-AUC (`metrics.json`).
- **Quality gate**: `evaluate.min_accuracy` in `params.yaml` (default `0.90`).

---

## ⚙️ Setup

### 1. Create a Hugging Face account + token

- Go to https://huggingface.co/settings/tokens
- Create a token with **Write** access
- Copy it — you'll paste it into GitHub next

### 2. Create the GitHub repo and push this code

```bash
cd Lab_05
git init
git add .
git commit -m "Initial MLOps pipeline"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

### 3. Add your HF token as a GitHub secret

In your GitHub repo: **Settings → Secrets and variables → Actions → New repository secret**

- Name: `HF_TOKEN`
- Value: the token from step 1

### 4. Add your target HF repo as a GitHub variable

Same page, **Variables** tab → **New repository variable**

- Name: `HF_REPO_ID`
- Value: `your-hf-username/your-model-name` (e.g. `ilamathiv/breast-cancer-rf`) — created automatically on first successful run if it doesn't exist yet.

### 5. Push to main

That's it — the workflow runs automatically. Check the **Actions** tab in GitHub to watch it, and once `deploy_to_huggingface` finishes, your model is live at `https://huggingface.co/your-hf-username/your-model-name`.

---

## 🎚️ Adjusting the Quality Gate

Edit `evaluate.min_accuracy` in `params.yaml`. Anything scoring below that never reaches Hugging Face — the `deploy_to_huggingface` job simply doesn't run, and you'll see the `train_and_evaluate` job marked failed (red ❌) in the Actions tab with the exact accuracy printed in its log.

---

## 🖥️ Try It Locally First (recommended)

```bash
pip install -r requirements.txt
python src/prepare.py
python src/train.py
python src/evaluate.py
cat metrics.json
```

To also test the deploy step locally (optional):

```bash
export HF_TOKEN=<your-token>
export HF_REPO_ID=<your-username>/<your-model-name>
python src/deploy_to_hf.py
```

---

## 📝 Notes

- The `deploy_to_huggingface` job deliberately re-runs `prepare → train → evaluate` rather than downloading artifacts from the `train_and_evaluate` job — this keeps the deployed model reproducible directly from source rather than depending on cross-job artifact passing.
- Pull requests trigger `test` and `train_and_evaluate` (so you get gate feedback before merging) but never `deploy_to_huggingface` — only a direct push to `main` deploys.
- `params.yaml` is the single source of truth for hyperparameters and the quality gate — no values are hardcoded in the scripts.
