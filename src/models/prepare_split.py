
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


DATA_PATH = Path("data/processed/appointments_features.csv")
TRAIN_PATH = Path("data/processed/train.csv")
TEST_PATH = Path("data/processed/test.csv")


def prepare_split():
    df = pd.read_csv(
        DATA_PATH,
        dtype={
            "PatientId": "string",
            "AppointmentID": "string",
        },
    )

    X = df.drop(columns=["NoShow"])
    y = df["NoShow"]
    groups = df["PatientId"]

    # Keep every patient's appointments in one split only
    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    train_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()

    # Verify that no patient appears in both datasets
    train_patients = set(train_df["PatientId"])
    test_patients = set(test_df["PatientId"])

    overlap = train_patients.intersection(test_patients)

    assert len(overlap) == 0, "Patient leakage detected!"

    TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(TRAIN_PATH, index=False)
    test_df.to_csv(TEST_PATH, index=False)

    print("========== DATA SPLIT RESULTS ==========")

    print("\nTraining rows:", len(train_df))
    print("Testing rows:", len(test_df))

    print("\nTraining patients:", train_df["PatientId"].nunique())
    print("Testing patients:", test_df["PatientId"].nunique())

    print("\nPatient overlap:", len(overlap))

    print("\nTraining target distribution:")
    print((train_df["NoShow"].value_counts(normalize=True) * 100).round(2))

    print("\nTesting target distribution:")
    print((test_df["NoShow"].value_counts(normalize=True) * 100).round(2))

    print("\nSaved:")
    print(TRAIN_PATH)
    print(TEST_PATH)


if __name__ == "__main__":
    prepare_split()
