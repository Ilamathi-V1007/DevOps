import json
import os

import joblib
import numpy as np
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")
FEATURES_PATH = os.path.join(os.path.dirname(__file__), "feature_names.json")

model = joblib.load(MODEL_PATH)
with open(FEATURES_PATH) as f:
    FEATURE_NAMES = json.load(f)


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    if request.method == "POST":
        try:
            values = [float(request.form[name]) for name in FEATURE_NAMES]
            X = np.array(values).reshape(1, -1)
            prediction = round(float(model.predict(X)[0]), 3)
        except Exception as e:
            prediction = f"Error: {e}"
    return render_template("index.html", features=FEATURE_NAMES, prediction=prediction)


@app.route("/predict", methods=["POST"])
def predict_api():
    """JSON API: POST {"features": [f1, f2, ...]} -> {"prediction": value}"""
    try:
        data = request.get_json(force=True)
        values = data["features"]
        if len(values) != len(FEATURE_NAMES):
            return jsonify({"error": f"Expected {len(FEATURE_NAMES)} features, got {len(values)}"}), 400
        X = np.array(values).reshape(1, -1)
        pred = float(model.predict(X)[0])
        return jsonify({"prediction": pred})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
