
from pathlib import Path

import pandas as pd


RAW_PATH = Path("data/raw/KaggleV2-May-2016.csv")
CLEAN_PATH = Path("data/processed/appointments_clean.csv")


def clean_data():
    df = pd.read_csv(
        RAW_PATH,
        dtype={
            "PatientId": "string",
            "AppointmentID": "string",
        },
    )

    initial_rows = len(df)

    # Parse dates
    df["ScheduledDay"] = pd.to_datetime(
        df["ScheduledDay"], utc=True, errors="coerce"
    )
    df["AppointmentDay"] = pd.to_datetime(
        df["AppointmentDay"], utc=True, errors="coerce"
    )

    # Compare calendar dates, not timestamps
    scheduled_date = df["ScheduledDay"].dt.normalize()
    appointment_date = df["AppointmentDay"].dt.normalize()

    # Remove records with invalid dates or appointments before scheduling
    invalid_dates = (
        df["ScheduledDay"].isna()
        | df["AppointmentDay"].isna()
        | (appointment_date < scheduled_date)
    )

    print("Rows before cleaning:", initial_rows)
    print("Invalid scheduling/date records:", int(invalid_dates.sum()))

    df = df.loc[~invalid_dates].copy() 

    # Remove impossible negative ages
    negative_age = df["Age"] < 0
    print("Negative age records:", int(negative_age.sum()))

    df = df.loc[~negative_age].copy()


    # Save cleaned dataset
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_PATH, index=False)

    print("Rows after cleaning:", len(df))
    print("Rows removed:", initial_rows - len(df))
    print("Saved cleaned data to:", CLEAN_PATH)
    



if __name__ == "__main__":
    clean_data()
