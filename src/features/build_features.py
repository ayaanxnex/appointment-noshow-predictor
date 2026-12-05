
from pathlib import Path

import pandas as pd


INPUT_PATH = Path("data/processed/appointments_clean.csv")
OUTPUT_PATH = Path("data/processed/appointments_features.csv")


def build_features():
    df = pd.read_csv(
        INPUT_PATH,
        dtype={
            "PatientId": "string",
            "AppointmentID": "string",
        },
    )

    scheduled = pd.to_datetime(df["ScheduledDay"], utc=True)
    appointment = pd.to_datetime(df["AppointmentDay"], utc=True)

    # Time between booking and appointment
    df["LeadTimeDays"] = (
        appointment.dt.normalize() - scheduled.dt.normalize()
    ).dt.days

    # Calendar features
    df["AppointmentWeekday"] = appointment.dt.day_of_week
    df["ScheduledWeekday"] = scheduled.dt.day_of_week
    df["AppointmentMonth"] = appointment.dt.month

    # Convert target into binary form
    df["NoShow"] = df["No-show"].map({"No": 0, "Yes": 1})

    # Remove original target column
    df = df.drop(columns=["No-show"])

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print("Feature engineering completed!")
    print("Dataset shape:", df.shape)
    print("\nNew features:")
    print(df[[
        "LeadTimeDays",
        "AppointmentWeekday",
        "ScheduledWeekday",
        "AppointmentMonth",
        "NoShow",
    ]].head())

    print("\nLead time summary:")
    print(df["LeadTimeDays"].describe())


if __name__ == "__main__":
    build_features()
