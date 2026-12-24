SELECT COUNT(*)
FROM public.healthcare_patients;

SELECT *
FROM public.healthcare_patients
LIMIT 10;

SELECT
    "Department",
    COUNT(*) AS patient_count
FROM public.healthcare_patients
GROUP BY "Department"
ORDER BY patient_count DESC;

SELECT
    COUNT(*) FILTER (WHERE "Patient_Name" IS NULL) AS missing_names,
    COUNT(*) FILTER (WHERE "Doctor" IS NULL) AS missing_doctors,
    COUNT(*) FILTER (WHERE "Hospital" IS NULL) AS missing_hospitals
FROM public.healthcare_patients;
