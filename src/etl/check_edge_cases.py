import pandas as pd
from inspect_data import load_data

df = load_data()

print("\n========== UNUSUAL PATIENT IDS ==========")

mask = df["PatientId"].str.contains(
    r"[eE][+-]?\d+",
    na=False
)

print(df.loc[mask, ["PatientId", "AppointmentID"]].to_string(index=False))

print("\n========== NEGATIVE AGE RECORD ==========")

print(
    df.loc[df["Age"] < 0].to_string(index=False)
)

print("\n========== DATE CHECK ==========")

scheduled = pd.to_datetime(df["ScheduledDay"], utc=True)
appointment = pd.to_datetime(df["AppointmentDay"], utc=True)

print("Invalid scheduled dates:", scheduled.isna().sum())
print("Invalid appointment dates:", appointment.isna().sum())
print("Appointments before scheduling:", (appointment.dt.date < scheduled.dt.date).sum())
