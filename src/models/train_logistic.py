
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TRAIN_PATH = Path("data/processed/train.csv")
MODEL_PATH = Path("models/logistic_regression_cv.joblib")


def train_logistic():
    df = pd.read_csv(
        TRAIN_PATH,
        dtype={
            "PatientId": "string",
            "AppointmentID": "string",
        },
    )

    # Patient IDs are used for grouping, not prediction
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

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(max_iter=2000, random_state=42)),
        ]
    )

    # Hyperparameter search space
    param_distributions = {
        "model__C": [0.01, 0.1, 1, 10, 100],
        "model__class_weight": [None, "balanced"],
    }

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=10,
        scoring="average_precision",
        cv=cv,
        refit=True,
        random_state=42,
        n_jobs=-1,
        verbose=1,
        return_train_score=True,
    )

    print("Starting Logistic Regression hyperparameter search...")

    search.fit(X, y, groups=groups)

    best_index = search.best_index_
    best_std = search.cv_results_["std_test_score"][best_index]

    print("\n========== LOGISTIC REGRESSION RESULTS ==========")
    print("Best parameters:", search.best_params_)
    print(f"Best CV PR-AUC: {search.best_score_:.4f}")
    print(f"CV standard deviation: {best_std:.4f}")
    print("Number of CV folds:", cv.get_n_splits())
    print("Total model fits:", search.n_iter * cv.get_n_splits())

    # Save the best fitted Pipeline
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(search.best_estimator_, MODEL_PATH)

    print("\nSaved best Pipeline to:", MODEL_PATH)


if __name__ == "__main__":
    train_logistic()
