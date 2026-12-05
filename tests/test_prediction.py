
import joblib
import pandas as pd
from pathlib import Path

def test_saved_model_prediction():
    model_path = Path("models/random_forest_cv.joblib")

    model = joblib.load(model_path)

    sample = pd.DataFrame([{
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

    probability = model.predict_proba(sample)[0][1]

    assert 0 <= probability <= 1
