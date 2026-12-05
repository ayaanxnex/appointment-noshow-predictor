
import pandas as pd

df = pd.read_csv(
    "data/processed/appointments_features.csv",
    dtype={"PatientId": "string", "AppointmentID": "string"},
)

print("========== FEATURE VALIDATION ==========")

print("\nDataset shape:", df.shape)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

print("\nTarget distribution:")
print(df["NoShow"].value_counts())

print("\nTarget percentages:")
print(
    (df["NoShow"].value_counts(normalize=True) * 100).round(2)
)

print("\nLead time negative values:",
      (df["LeadTimeDays"] < 0).sum())

print("\nUnique patients:", df["PatientId"].nunique())

print("\nUnique appointments:", df["AppointmentID"].nunique())

print("\nFeature validation completed!")
