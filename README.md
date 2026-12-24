# Patient Readmission Prediction

Educational prototype using FastAPI and Streamlit. Not for clinical decisions.

## Results (25 test patients)
- Accuracy: 56%
- Baseline (always "Yes"): 64%
- Recall for "Yes": 69% (11 of 16)
- Recall for "No": 33% (3 of 9)

The model does not beat the baseline, so its predictions are not reliable.

## Run
    python -m pip install -r requirements.txt
    python -m uvicorn app:app
    python -m streamlit run streamlit_app.py   # in a second terminal

## Confusion matrix
![Confusion matrix](confusion_matrix.png)

## Tech stack
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Joblib, FastAPI, PostgreSQL, HTML/CSS/JavaScript, Swagger UI, VS Code

## Web page (HTML frontend)
    python -m uvicorn web:app --port 8001
Then open http://127.0.0.1:8001/ui
