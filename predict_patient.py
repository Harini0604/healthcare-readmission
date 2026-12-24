import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# 1. Locate and load trained model
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "readmission_model.pkl"

if not MODEL_PATH.exists():
    raise FileNotFoundError("readmission_model.pkl not found!")

model = joblib.load(MODEL_PATH)

# 2. Get original training feature columns
feature_columns = list(model.feature_names_in_)

# 3. Identify numeric and categorical features
preprocessor = model.named_steps["preprocessing"]

numeric_features = []
categorical_features = []

for name, transformer, columns in preprocessor.transformers_:
    if name == "numeric":
        numeric_features = list(columns)
    elif name == "categorical":
        categorical_features = list(columns)

print("\n========================================")
print(" HEALTHCARE READMISSION PREDICTION")
print("========================================")

print("\nEnter patient information.")
print("Press Enter to leave a field missing.")

patient = {}

# 4. Collect patient information
for column in feature_columns:

    value = input(f"Enter {column}: ").strip()

    if value == "":
        patient[column] = np.nan

    elif column in numeric_features:
        try:
            patient[column] = float(value)
        except ValueError:
            print("Invalid number. Please enter a numeric value.")
            patient[column] = np.nan

    else:
        patient[column] = value

# 5. Create input DataFrame
patient_df = pd.DataFrame(
    [patient],
    columns=feature_columns
)

# 6. Generate prediction
prediction = model.predict(patient_df)[0]

probabilities = model.predict_proba(patient_df)[0]

print("\n========================================")
print("          PREDICTION RESULT")
print("========================================")

print("Predicted Readmission:", prediction)

print("\nPrediction probabilities:")

for label, probability in zip(model.classes_, probabilities):
    print(f"{label}: {probability * 100:.2f}%")

print("\n========================================")
print("Educational prototype only.")
print("Not intended for clinical decisions.")
print("========================================")
