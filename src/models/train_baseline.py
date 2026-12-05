
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TRAIN_PATH = Path("data/processed/train.csv")


def train_baseline():
    df = pd.read_csv(
        TRAIN_PATH,
        dtype={
            "PatientId": "string",
            "AppointmentID": "string",
        },
    )

    # PatientId is used for grouping, never as a model feature
    groups = df["PatientId"]
    y = df["NoShow"]

    numeric_features = [
        "Age",
        "Scholarship",
        "Hipertension",
        "Diabetes",
        "Alcoholism",
        "LeadTimeDays",
        "AppointmentWeekday",
        "ScheduledWeekday",
        "AppointmentMonth",
    ]

    categorical_features = [
        "Gender",
        "Neighbourhood",
        "Handcap",
    ]

    feature_columns = numeric_features + categorical_features
    X = df[feature_columns]

    # Numeric preprocessing
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # Categorical preprocessing
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    # Combine preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    # Complete baseline Pipeline
    baseline_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", DummyClassifier(strategy="prior")),
        ]
    )

    # Patient-aware cross-validation
    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    scoring = {
        "average_precision": "average_precision",
        "roc_auc": "roc_auc",
        "accuracy": "accuracy",
    }

    results = cross_validate(
        baseline_pipeline,
        X,
        y,
        groups=groups,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
    )

    print("========== BASELINE MODEL RESULTS ==========")

    for metric in scoring:
        scores = results[f"test_{metric}"]

        print(
            f"{metric}: "
            f"{scores.mean():.4f} "
            f"+/- {scores.std():.4f}"
        )

    print("\nNumber of CV folds:", cv.get_n_splits())
    print("Total baseline fits:", cv.get_n_splits())
    print("\nBaseline evaluation completed!")


if __name__ == "__main__":
    train_baseline()
