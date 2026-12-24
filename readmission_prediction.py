import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Project folder
BASE_DIR = Path(__file__).resolve().parent

# 1. Load dataset
df = pd.read_csv(BASE_DIR / "healthcare_cleaned.csv")

print("Dataset Shape:", df.shape)
print("\nAvailable Columns:")
print(df.columns.tolist())

# 2. Target column
target = "Readmission_30_Days"

if target not in df.columns:
    raise ValueError(f"Target column '{target}' not found.")

# 3. Clean target labels
df[target] = df[target].astype(str).str.strip().str.lower()

df[target] = df[target].replace({
    "yes": "Yes",
    "no": "No"
})

df = df[df[target].isin(["Yes", "No"])].copy()

print("\nReadmission Class Distribution:")
print(df[target].value_counts())

if df[target].nunique() < 2:
    raise ValueError("Both Yes and No labels are required.")

if df[target].value_counts().min() < 2:
    raise ValueError("At least two records per class are required.")

# 4. Select features
columns_to_drop = [
    "Readmission_30_Days",
    "Patient_ID",
    "Patient_Name"
]

X = df.drop(columns=columns_to_drop, errors="ignore")
y = df[target]

# Remove date columns
date_columns = [
    col for col in X.columns
    if "date" in col.lower()
]

X = X.drop(columns=date_columns, errors="ignore")

# 5. Identify feature types
numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=["number"]
).columns.tolist()

print("\nNumeric Features:", numeric_features)
print("Categorical Features:", categorical_features)

# 6. Preprocessing
numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ]
)

# 7. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# 8. Create model
model = Pipeline(steps=[
    ("preprocessing", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    ))
])

# 9. Train model
model.fit(X_train, y_train)

print("\nModel Training Completed!")

# 10. SAVE MODEL IMMEDIATELY
model_path = BASE_DIR / "readmission_model.pkl"

joblib.dump(model, model_path)

print("\nMODEL SAVED SUCCESSFULLY!")
print("Saved Location:", model_path)
print("File Exists:", model_path.exists())

# 11. Predictions
y_pred = model.predict(X_test)

# 12. Evaluation
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

# 13. Confusion Matrix
labels = ["No", "Yes"]

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Patient Readmission Prediction")
plt.tight_layout()

# Save confusion matrix
image_path = BASE_DIR / "confusion_matrix.png"
plt.savefig(image_path)

print("\nConfusion matrix saved:", image_path)

# Close plot without blocking execution
plt.close()

print("\n===== PROJECT EXECUTION COMPLETED =====")
