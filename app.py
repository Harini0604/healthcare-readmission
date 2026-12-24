import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from typing import Any
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "readmission_model.pkl"

# Load trained model
if not MODEL_PATH.exists():
    raise FileNotFoundError("readmission_model.pkl is missing")

model = joblib.load(MODEL_PATH)

# Get training feature names
feature_columns = list(model.feature_names_in_)

# Get numeric feature names
preprocessor = model.named_steps["preprocessing"]

numeric_features = []

for name, transformer, columns in preprocessor.transformers_:
    if name == "numeric":
        numeric_features = list(columns)

# Create FastAPI application
app = FastAPI(
    title="Healthcare Readmission Prediction API",
    description="Educational patient readmission prediction prototype",
    version="1.0"
)


class PatientData(BaseModel):
    patient: dict[str, Any]


@app.get("/")
def home():
    return {
        "message": "Healthcare Readmission API is running",
        "status": "success"
    }


@app.get("/features")
def get_features():
    return {
        "required_features": feature_columns
    }


@app.post("/predict")
def predict(data: PatientData):

    try:
        patient = data.patient

        # Validate supplied feature names
        unknown = set(patient) - set(feature_columns)

        if unknown:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown features: {sorted(unknown)}"
            )

        # Fill omitted fields as missing
        row = {
            column: patient.get(column, np.nan)
            for column in feature_columns
        }

        # Convert numeric inputs
        for column in numeric_features:
            if pd.notna(row[column]):
                try:
                    row[column] = float(row[column])
                except (ValueError, TypeError):
                    raise HTTPException(
                        status_code=400,
                        detail=f"{column} must be numeric"
                    )

        patient_df = pd.DataFrame(
            [row],
            columns=feature_columns
        )

        prediction = model.predict(patient_df)[0]
        probabilities = model.predict_proba(patient_df)[0]

        return {
            "status": "success",
            "predicted_readmission": str(prediction),
            "probabilities": {
                str(label): round(float(probability) * 100, 2)
                for label, probability in zip(
                    model.classes_, probabilities
                )
            },
            "notice": "Educational prototype only. Not for clinical decisions."
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
