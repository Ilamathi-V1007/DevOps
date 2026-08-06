# --- Add this as a NEW CELL at the end of your Colab notebook, after training ---
import json
import joblib

# Pick whichever model performed best (lowest rmse / highest r2) from results_df
best_model_name = results_df["rmse"].idxmin()
best_model = models[best_model_name]
print(f"Best model: {best_model_name}")

# Save the model
joblib.dump(best_model, "model.pkl")

# Save feature names so the web app can build the right input form.
# If you're using the original Boston dataset, these are its 13 standard columns.
# If it fell back to California housing, use fetch_california_housing().feature_names instead.
boston_feature_names = [
    "CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM", "AGE",
    "DIS", "RAD", "TAX", "PTRATIO", "B", "LSTAT"
]
with open("feature_names.json", "w") as f:
    json.dump(boston_feature_names, f)

# Download both files to your machine
from google.colab import files
files.download("model.pkl")
files.download("feature_names.json")
