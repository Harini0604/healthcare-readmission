
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from getpass import getpass

# ==========================================
# STEP 1: READ CLEANED CSV
# ==========================================

csv_file = "healthcare_cleaned.csv"

df = pd.read_csv(
    csv_file,
    parse_dates=["Admission_Date", "Discharge_Date"]
)

print("CSV loaded successfully!")
print("Rows:", len(df))
print("Columns:", len(df.columns))

# ==========================================
# STEP 2: POSTGRESQL CONNECTION DETAILS
# ==========================================

host = "localhost"
port = 5432
database = "healthcare_db"
username = "postgres"

# Enter your PostgreSQL password securely
password = getpass("Enter PostgreSQL password: ")

# ==========================================
# STEP 3: CREATE DATABASE CONNECTION
# ==========================================

connection_url = URL.create(
    drivername="postgresql+psycopg2",
    username=username,
    password=password,
    host=host,
    port=port,
    database=database
)

engine = create_engine(
    connection_url,
    pool_pre_ping=True
)

# ==========================================
# STEP 4: TEST DATABASE CONNECTION
# ==========================================

try:

    with engine.connect() as connection:

        result = connection.execute(
            text("SELECT version();")
        )

        print("\nPostgreSQL Connected Successfully!")

        print(result.scalar())

    # ======================================
    # STEP 5: UPLOAD CSV TO PUBLIC SCHEMA
    # ======================================

    table_name = "healthcare_patients"

    df.to_sql(
        name=table_name,
        con=engine,
        schema="public",
        if_exists="replace",
        index=False,
        chunksize=500,
        method="multi"
    )

    print("\nCSV uploaded successfully!")

    print("Database:", database)
    print("Schema: public")
    print("Table:", table_name)

    # ======================================
    # STEP 6: VERIFY UPLOADED DATA
    # ======================================

    with engine.connect() as connection:

        result = connection.execute(
            text("""
                SELECT COUNT(*)
                FROM public.healthcare_patients;
            """)
        )

        total_rows = result.scalar()

        print("\nTotal rows uploaded:", total_rows)

        result = connection.execute(
            text("""
                SELECT *
                FROM public.healthcare_patients
                LIMIT 5;
            """)
        )

        print("\nFirst 5 Records:")

        for row in result.fetchall():
            print(row)

except Exception as e:

    print("\nDatabase Connection or Upload Failed!")
    print("Error:", e)

finally:

    engine.dispose()
    print("\nDatabase connection closed.")
