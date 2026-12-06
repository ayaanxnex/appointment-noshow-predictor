
from pathlib import Path

import json

import joblib
import pandas as pd

MODEL_PATH = Path("models/random_forest_cv.joblib")
THRESHOLD_PATH = Path("models/threshold.json")

# Same threshold the final evaluation selected (single source of truth)
THRESHOLD = json.loads(THRESHOLD_PATH.read_text())["threshold"]

print("Loading saved Random Forest model...")

model = joblib.load(MODEL_PATH)

new_appointment = pd.DataFrame([{
    "Age": 35,
    "Gender": "F",
    "Scholarship": 0,
    "Hipertension": 0,
    "Diabetes": 0,
    "Alcoholism": 0,
    "Handcap": 0,
    "Neighbourhood": "JARDIM CAMBURI",
    "LeadTimeDays": 10,
    "AppointmentWeekday": 2,
    "ScheduledWeekday": 0,
    "AppointmentMonth": 5
}])

probability = model.predict_proba(new_appointment)[0][1]
prediction = int(probability >= THRESHOLD)

print("\n========== NEW APPOINTMENT PREDICTION ==========")
print(f"No-show probability: {probability:.2%}")

if prediction == 1:
    print("Prediction: Patient is likely to MISS the appointment.")
else:
    print("Prediction: Patient is likely to ATTEND the appointment.")
