
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict


TRAIN_PATH = Path("data/processed/train.csv")
TEST_PATH = Path("data/processed/test.csv")
MODEL_PATH = Path("models/random_forest_cv.joblib")

OUTPUT_PATH = Path("outputs/final_test_predictions.csv")
THRESHOLD_PATH = Path("models/threshold.json")

NUMERIC_FEATURES = [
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

CATEGORICAL_FEATURES = [
    "Gender",
    "Neighbourhood",
    "Handcap",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def evaluate_final():
    print("Loading datasets and saved model...")

    train_df = pd.read_csv(
        TRAIN_PATH,
        dtype={"PatientId": "string", "AppointmentID": "string"},
    )

    test_df = pd.read_csv(
        TEST_PATH,
        dtype={"PatientId": "string", "AppointmentID": "string"},
    )

    model = joblib.load(MODEL_PATH)

    X_train = train_df[FEATURES]
    y_train = train_df["NoShow"]
    groups = train_df["PatientId"]

    X_test = test_df[FEATURES]
    y_test = test_df["NoShow"]

    # Generate out-of-fold probabilities using training data only
    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    print("\nGenerating training out-of-fold predictions...")

    oof_probabilities = cross_val_predict(
        model,
        X_train,
        y_train,
        groups=groups,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    # Select threshold using the project's assumed cost ratio:
    # missed no-show = 5, unnecessary reminder = 1
    thresholds = np.arange(0.01, 1.00, 0.01)

    best_threshold = 0.5
    best_cost = float("inf")

    for threshold in thresholds:
        predictions = (oof_probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_train,
            predictions,
            labels=[0, 1],
        ).ravel()

        cost = (fn * 5) + (fp * 1)

        if cost < best_cost:
            best_cost = cost
            best_threshold = threshold

    print("\n========== TRAINING THRESHOLD ==========")
    print(f"Selected threshold: {best_threshold:.2f}")
    print(f"Estimated training CV cost: {best_cost}")

    # Evaluate untouched test set only after threshold selection
    print("\nEvaluating on untouched test data...")

    test_probabilities = model.predict_proba(X_test)[:, 1]
    test_predictions = (
        test_probabilities >= best_threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        test_predictions,
        labels=[0, 1],
    ).ravel()

    print("\n========== FINAL TEST RESULTS ==========")

    print(f"PR-AUC: {average_precision_score(y_test, test_probabilities):.4f}")
    print(f"ROC-AUC: {roc_auc_score(y_test, test_probabilities):.4f}")
    print(f"Accuracy: {accuracy_score(y_test, test_predictions):.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, test_predictions, labels=[0, 1]))

    print("\nConfusion Matrix Interpretation:")
    print("True Negatives:", tn)
    print("False Positives:", fp)
    print("False Negatives:", fn)
    print("True Positives:", tp)

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            test_predictions,
            labels=[0, 1],
            target_names=["Showed up", "No-show"],
            zero_division=0,
        )
    )

    # Save test predictions
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    output = test_df[["PatientId", "AppointmentID"]].copy()
    output["ActualNoShow"] = y_test.to_numpy()
    output["PredictedNoShow"] = test_predictions
    output["NoShowProbability"] = test_probabilities

    output.to_csv(OUTPUT_PATH, index=False)

    # Persist the threshold so the API and predict_new.py never disagree
    THRESHOLD_PATH.write_text(
        json.dumps(
            {
                "threshold": round(float(best_threshold), 2),
                "cost_ratio_fn_to_fp": 5,
                "test_pr_auc": round(float(average_precision_score(y_test, test_probabilities)), 4),
                "test_roc_auc": round(float(roc_auc_score(y_test, test_probabilities)), 4),
                "test_accuracy": round(float(accuracy_score(y_test, test_predictions)), 4),
                "no_show_recall": round(float(tp / (tp + fn)), 4),
                "no_show_precision": round(float(tp / (tp + fp)), 4),
            },
            indent=2,
        )
    )
    print("Saved threshold and metrics to:", THRESHOLD_PATH)

    print("\nSaved test predictions to:", OUTPUT_PATH)
    print("\nFinal evaluation completed!")


if __name__ == "__main__":
    evaluate_final()
