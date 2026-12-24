
try:
    import pandas as pd  # pyright: ignore[reportMissingModuleSource]
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "pandas is required. Install it with: python -m pip install pandas openpyxl"
    ) from exc

try:
    import numpy as np  # pyright: ignore[reportMissingImports]
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "numpy is required. Install it with: python -m pip install numpy"
    ) from exc

import re
from pathlib import Path

# ==========================================
# STEP 1: FILE PATH
# ==========================================

file_path = Path(r"C:\Users\Ranjith\Downloads\healthcare_industry_messy_dataset.xlsx")

# ==========================================
# STEP 2: READ EXCEL FILE
# ==========================================

df = pd.read_excel(file_path)

print("Original Dataset Shape:", df.shape)

print("\nFirst 5 Rows:")
print(df.head())

# ==========================================
# STEP 3: CONVERT EXCEL INTO CSV
# ==========================================

df.to_csv(
    "healthcare_original.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nExcel successfully converted into CSV!")

# ==========================================
# STEP 4: CHECK MISSING VALUES
# ==========================================

print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())

# ==========================================
# STEP 5: REMOVE EXTRA SPACES
# ==========================================

for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].apply(
        lambda x: x.strip() if isinstance(x, str) else x
    )

# Convert common text placeholders into missing values
df.replace(
    ["", "unknown", "Unknown", "N/A", "n/a", "NULL", "null"],
    np.nan,
    inplace=True
)

# ==========================================
# STEP 6: REMOVE DUPLICATES
# ==========================================

before = len(df)

df.drop_duplicates(inplace=True)

print("\nDuplicate rows removed:", before - len(df))

# Patient_ID is the patient-level unique identifier.
# Remove records with missing IDs and retain the first
# record when an ID is repeated.

df.dropna(subset=["Patient_ID"], inplace=True)

before = len(df)

df.drop_duplicates(
    subset=["Patient_ID"],
    keep="first",
    inplace=True
)

print("Duplicate Patient IDs removed:", before - len(df))

# ==========================================
# STEP 7: CLEAN AGE
# ==========================================

df["Age"] = pd.to_numeric(
    df["Age"], errors="coerce"
)

# Valid age range: 0 to 110
df.loc[
    (df["Age"] < 0) | (df["Age"] > 110),
    "Age"
] = np.nan

df["Age"] = df["Age"].fillna(
    df["Age"].median()
)

# ==========================================
# STEP 8: CLEAN GENDER
# ==========================================

df["Gender"] = df["Gender"].astype("string").str.strip().str.lower()

gender_map = {
    "female": "Female",
    "f": "Female",
    "male": "Male",
    "m": "Male"
}

df["Gender"] = df["Gender"].map(gender_map)

df["Gender"] = df["Gender"].fillna("Unknown")

# ==========================================
# STEP 9: CLEAN HOSPITAL
# ==========================================

df["Hospital"] = (
    df["Hospital"]
    .astype("string")
    .str.strip()
    .str.lower()
)

hospital_map = {
    "metrohealth": "Metro Health",
    "metro health": "Metro Health",
    "city care hospital": "City Care Hospital",
    "greenlife medical": "GreenLife Medical"
}

df["Hospital"] = df["Hospital"].map(
    hospital_map
).fillna("Unknown")

# ==========================================
# STEP 10: CLEAN DEPARTMENT
# ==========================================

df["Department"] = (
    df["Department"]
    .astype("string")
    .str.strip()
    .str.lower()
)

department_map = {
    "cardiology": "Cardiology",
    "neurology": "Neurology",
    "pediatrics": "Pediatrics",
    "emergency": "Emergency",
    "orthopaedics": "Orthopedics",
    "orthopedics": "Orthopedics"
}

df["Department"] = df["Department"].map(
    department_map
).fillna("Unknown")

# ==========================================
# STEP 11: CLEAN PAYMENT MODE
# ==========================================

df["Payment_Mode"] = (
    df["Payment_Mode"]
    .astype("string")
    .str.strip()
    .str.lower()
)

payment_map = {
    "cash": "Cash",
    "insurance": "Insurance",
    "credit card": "Credit Card"
}

df["Payment_Mode"] = df["Payment_Mode"].map(
    payment_map
).fillna("Unknown")

# ==========================================
# STEP 12: CLEAN READMISSION
# ==========================================

df["Readmission_30_Days"] = (
    df["Readmission_30_Days"]
    .astype("string")
    .str.strip()
    .str.lower()
)

readmission_map = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No"
}

df["Readmission_30_Days"] = (
    df["Readmission_30_Days"]
    .map(readmission_map)
    .fillna("Unknown")
)

# ==========================================
# STEP 13: CLEAN DATE COLUMNS
# ==========================================

def clean_date(value):

    if pd.isna(value):
        return pd.NaT

    # Handle Excel serial date numbers
    if isinstance(value, (int, float, np.number)):
        return pd.to_datetime(
            value,
            unit="D",
            origin="1899-12-30",
            errors="coerce"
        )

    # Handle string dates
    return pd.to_datetime(
        value,
        dayfirst=True,
        errors="coerce"
    )


date_columns = [
    "Admission_Date",
    "Discharge_Date"
]

for col in date_columns:
    df[col] = df[col].apply(clean_date)

# Discharge cannot be before admission
invalid_dates = (
    df["Discharge_Date"] < df["Admission_Date"]
)

df.loc[invalid_dates, "Discharge_Date"] = pd.NaT

# ==========================================
# STEP 14: CLEAN LENGTH OF STAY
# ==========================================

df["Length_of_Stay_Days"] = pd.to_numeric(
    df["Length_of_Stay_Days"],
    errors="coerce"
)

df.loc[
    df["Length_of_Stay_Days"] < 0,
    "Length_of_Stay_Days"
] = np.nan

# Calculate stay using admission and discharge dates
calculated_stay = (
    df["Discharge_Date"] - df["Admission_Date"]
).dt.days

# Use calculated duration when available
df["Length_of_Stay_Days"] = (
    df["Length_of_Stay_Days"]
    .fillna(calculated_stay)
)

df["Length_of_Stay_Days"] = (
    df["Length_of_Stay_Days"]
    .fillna(df["Length_of_Stay_Days"].median())
)

# ==========================================
# STEP 15: CLEAN BILL AMOUNT
# ==========================================

df["Bill_Amount_INR"] = (
    df["Bill_Amount_INR"]
    .astype("string")
    .str.replace(",", "", regex=False)
    .str.replace("₹", "", regex=False)
    .str.strip()
)

df["Bill_Amount_INR"] = pd.to_numeric(
    df["Bill_Amount_INR"],
    errors="coerce"
)

# Negative bills are invalid
df.loc[
    df["Bill_Amount_INR"] < 0,
    "Bill_Amount_INR"
] = np.nan

df["Bill_Amount_INR"] = (
    df["Bill_Amount_INR"]
    .fillna(df["Bill_Amount_INR"].median())
)

# ==========================================
# STEP 16: CLEAN SATISFACTION SCORE
# ==========================================

df["Satisfaction_Score"] = pd.to_numeric(
    df["Satisfaction_Score"],
    errors="coerce"
)

# Valid satisfaction score: 1 to 10
df.loc[
    (df["Satisfaction_Score"] < 1) |
    (df["Satisfaction_Score"] > 10),
    "Satisfaction_Score"
] = np.nan

df["Satisfaction_Score"] = (
    df["Satisfaction_Score"]
    .fillna(df["Satisfaction_Score"].median())
)

# ==========================================
# STEP 17: CLEAN OTHER TEXT COLUMNS
# ==========================================

text_columns = [
    "Patient_Name",
    "Diagnosis",
    "Doctor"
]

for col in text_columns:
    df[col] = (
        df[col]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
        .fillna("Unknown")
    )

# ==========================================
# STEP 18: FINAL MISSING VALUE CHECK
# ==========================================

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# ==========================================
# STEP 19: SAVE CLEANED CSV
# ==========================================

output_file = "healthcare_cleaned.csv"

df.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig",
    date_format="%Y-%m-%d"
)

print("\n================================")
print("DATA CLEANING COMPLETED!")
print("================================")

print("Final Dataset Shape:", df.shape)

print("\nCleaned Dataset Preview:")
print(df.head())

print("\nFinal CSV Saved Successfully:", output_file)
