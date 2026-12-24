import joblib
import pandas as pd
from fastapi.responses import FileResponse
from app import app

@app.get("/fields")
def fields():
    model = joblib.load("readmission_model.pkl")
    if isinstance(model, dict):
        model = model.get("model") or model.get("pipeline")
    df = pd.read_csv("healthcare_cleaned.csv")
    out = []
    for c in model.feature_names_in_:
        if pd.api.types.is_numeric_dtype(df[c]):
            out.append({"name": c, "value": float(df[c].median().round())})
        else:
            out.append({"name": c, "options": df[c].dropna().unique().tolist()})
    return out

@app.get("/ui")
def ui():
    return FileResponse("index.html")
