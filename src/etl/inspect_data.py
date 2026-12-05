from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT_DIR / "data" / "raw" / "KaggleV2-May-2016.csv"


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    return pd.read_csv(
        DATA_PATH,
        dtype={
            "PatientId": "string",
            "AppointmentID": "string"
        }
    )


def inspect_data(df):
    print("\n========== DATASET OVERVIEW ==========")
    print("Dataset shape:", df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst five rows:")
    print(df.head().to_string())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:", df.duplicated().sum())

    print("\nTarget distribution:")
    print(df["No-show"].value_counts())

    print("\nTarget percentages:")
    print(
        df["No-show"].value_counts(normalize=True)
        .mul(100).round(2)
    )

    print("\nUnique patients:", df["PatientId"].nunique())
    print("Unique appointments:", df["AppointmentID"].nunique())

    print("\nAge statistics:")
    print(df["Age"].describe())

    print("\nNegative ages:", (df["Age"] < 0).sum())

    print("\nHandcap values:")
    print(df["Handcap"].value_counts(dropna=False))

    scientific_ids = df["PatientId"].str.contains(
        r"[eE][+-]?\d+",
        na=False
    )

    print("\nPatient IDs containing scientific notation:")
    print(scientific_ids.sum())


if __name__ == "__main__":
    data = load_data()
    inspect_data(data)
