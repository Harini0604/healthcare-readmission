import joblib
import pandas as pd
import requests
import streamlit as st

st.title("Patient Readmission Prediction")
st.caption("Educational prototype, not for medical decisions.")

model = joblib.load("readmission_model.pkl")
if isinstance(model, dict):
    model = model.get("model") or model.get("pipeline")
cols = getattr(model, "feature_names_in_", None)
if cols is None:
    st.error("Could not read field names from the model. Please share app.py.")
    st.stop()

df = pd.read_csv("healthcare_cleaned.csv")
patient = {}
for c in cols:
    if c not in df:
        patient[c] = st.text_input(c)
    elif pd.api.types.is_integer_dtype(df[c]):
        patient[c] = st.number_input(c, value=int(df[c].median()), step=1)
    elif pd.api.types.is_float_dtype(df[c]):
        patient[c] = st.number_input(c, value=float(df[c].median()))
    else:
        patient[c] = st.selectbox(c, df[c].dropna().unique().tolist())

if st.button("Predict"):
    r = requests.post("http://127.0.0.1:8000/predict", json={"patient": patient})
    if r.ok:
        st.json(r.json())
    else:
        st.error(r.text)
