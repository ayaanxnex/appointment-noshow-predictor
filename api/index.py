from datetime import date
from pathlib import Path
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import json

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "models" / "random_forest_cv.joblib"
PUBLIC_DIR = ROOT_DIR / "public"
THRESHOLD_PATH = ROOT_DIR / "models" / "threshold.json"
app = FastAPI(
    title="Appointment No-Show Predictor API",
    description="Predicts the likelihood of a patient missing an appointment.",
    version="1.0.0",
)

model = joblib.load(MODEL_PATH)

# Threshold and test metrics are written by src/evaluation/evaluate_final.py
META = json.loads(THRESHOLD_PATH.read_text())
THRESHOLD = META["threshold"]

# Read the exact categories learned during model training.
preprocessor = model.named_steps["preprocessor"]
categorical_transformer = preprocessor.named_transformers_["cat"]
encoder = categorical_transformer.named_steps["onehot"]

ALLOWED_CATEGORIES = {
    column: set(categories.tolist())
    for column, categories in zip(
        ["Gender", "Neighbourhood", "Handcap"],
        encoder.categories_,
    )
}


class AppointmentInput(BaseModel):
    age: int = Field(ge=0, le=120)
    gender: str
    scholarship: int = Field(ge=0, le=1)
    hypertension: int = Field(ge=0, le=1)
    diabetes: int = Field(ge=0, le=1)
    alcoholism: int = Field(ge=0, le=1)
    handicap: int = Field(ge=0, le=4)
    neighbourhood: str
    scheduled_date: date
    appointment_date: date


if PUBLIC_DIR.exists():
    @app.get("/")
    def home():
        return FileResponse(PUBLIC_DIR / "index.html")


@app.get("/api/meta")
def meta():
    return {
        **META,
        "neighbourhoods": sorted(ALLOWED_CATEGORIES["Neighbourhood"]),
    }


@app.get("/api/health")
def health():
    return {"status": "healthy", "model": "Random Forest"}


@app.post("/api/predict")
def predict(data: AppointmentInput):
    if data.appointment_date < data.scheduled_date:
        raise HTTPException(
            status_code=400,
            detail="Appointment date cannot be before the scheduled date.",
        )

    values_to_validate = {
        "Gender": data.gender,
        "Neighbourhood": data.neighbourhood,
        "Handcap": data.handicap,
    }

    for field, value in values_to_validate.items():
        if value not in ALLOWED_CATEGORIES[field]:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid {field} value: {value}",
            )

    lead_time = (
        data.appointment_date - data.scheduled_date
    ).days

    features = {
        "Age": data.age,
        "Scholarship": data.scholarship,
        "Hipertension": data.hypertension,
        "Diabetes": data.diabetes,
        "Alcoholism": data.alcoholism,
        "LeadTimeDays": lead_time,
        "AppointmentWeekday": data.appointment_date.weekday(),
        "ScheduledWeekday": data.scheduled_date.weekday(),
        "AppointmentMonth": data.appointment_date.month,
        "Gender": data.gender,
        "Neighbourhood": data.neighbourhood,
        "Handcap": data.handicap,
    }

    input_df = pd.DataFrame(
        [features],
        columns=model.feature_names_in_,
    )

    probability = float(model.predict_proba(input_df)[0][1])
    prediction = int(probability >= THRESHOLD)

    return {
        "prediction": prediction,
        "result": "Likely to miss appointment" if prediction else "Likely to attend appointment",
        "no_show_probability": round(probability, 4),
        "attendance_probability": round(1 - probability, 4),
        "threshold": THRESHOLD,
        "lead_time_days": lead_time,
    }
if PUBLIC_DIR.exists():
    app.mount(
        "/",
        StaticFiles(directory=PUBLIC_DIR, html=True),
        name="frontend"
    )