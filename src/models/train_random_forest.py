
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TRAIN_PATH = Path("data/processed/train.csv")
MODEL_PATH = Path("models/random_forest_cv.joblib")


def train_random_forest():
    # Load training dataset
    df = pd.read_csv(
        TRAIN_PATH,
        dtype={
            "PatientId": "string",
            "AppointmentID": "string",
        },
    )

    # Patient ID is only used for grouping
    groups = df["PatientId"]
    y = df["NoShow"]

    # Define numerical features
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

    # Define categorical features
    categorical_features = [
        "Gender",
        "Neighbourhood",
        "Handcap",
    ]

    X = df[numeric_features + categorical_features]

    # Numerical preprocessing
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

    # Complete machine learning Pipeline
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=60,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    # Hyperparameter search space
    param_distributions = {
        "model__max_depth": [10, 15],
        "model__min_samples_leaf": [5, 10],
        "model__max_features": ["sqrt"],
        "model__class_weight": [None, "balanced_subsample"],
    }

    # Patient-aware cross-validation
    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    # Randomized hyperparameter search
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=8,
        scoring="average_precision",
        cv=cv,
        refit=True,
        random_state=42,
        n_jobs=2,
        return_train_score=True,
        verbose=1,
    )

    print("Starting optimized Random Forest hyperparameter search...")

    search.fit(X, y, groups=groups)

    # Retrieve best results
    best_index = search.best_index_
    best_std = search.cv_results_["std_test_score"][best_index]

    print("\n========== RANDOM FOREST RESULTS ==========")

    print("Best parameters:", search.best_params_)

    print(f"Best CV PR-AUC: {search.best_score_:.4f}")

    print(f"CV standard deviation: {best_std:.4f}")

    print("Number of CV folds:", cv.get_n_splits())

    print(
        f"Mean train PR-AUC (best): "
        f"{search.cv_results_['mean_train_score'][best_index]:.4f}"
    )
    print("Parameter combinations:", search.n_iter)

    print("Total model fits:", search.n_iter * cv.get_n_splits())

    # Save best fitted Pipeline
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(search.best_estimator_, MODEL_PATH)

    print("\nSaved best Pipeline to:", MODEL_PATH)


if __name__ == "__main__":
    train_random_forest()
