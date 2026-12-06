# Appointment No-Show Predictor

A machine learning project that predicts whether a patient is likely to miss a scheduled medical appointment. The goal is to help healthcare providers identify potentially missed appointments and improve appointment management.

## Project Overview

This project uses the Medical Appointment No Shows dataset from Kaggle. It follows a complete machine learning workflow, from data inspection and cleaning to model training, hyperparameter tuning, final evaluation, and live prediction.

## Dataset

- **Source:** Kaggle — Medical Appointment No Shows
- **Original records:** 110,527
- **Records after cleaning:** 110,521
- **Target variable:** NoShow
- **Classes:** Showed up (0), No-show (1)

The raw dataset is not included in this repository. Download it from Kaggle and place `KaggleV2-May-2016.csv` inside `data/raw/`.

## Technologies

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Joblib
- FastAPI (prediction API)
- Pytest
- Plain HTML/CSS/JS front end (`public/`)

## Machine Learning Workflow

1. Inspect and understand the raw dataset.
2. Clean invalid records and dates.
3. Engineer appointment-related features.
4. Split data into training and test sets using patient-group-aware stratification.
5. Build preprocessing pipelines using `ColumnTransformer`.
6. Train a baseline Dummy Classifier.
7. Tune Logistic Regression and Random Forest using cross-validation.
8. Evaluate the selected model on an untouched test set.
9. Save and reload the trained pipeline.
10. Generate predictions for new appointment records.

## Model Performance

Random Forest was the best-performing model during cross-validation.

| Metric | Result |
|---|---:|
| Baseline CV PR-AUC | 0.2019 |
| Logistic Regression CV PR-AUC | 0.3086 |
| Random Forest CV PR-AUC | 0.3607 |
| Final Test PR-AUC | 0.3615 |
| Final Test ROC-AUC | 0.7333 |
| Final Test Accuracy | 0.5159 |
| No-show Recall | 0.94 |
| No-show Precision | 0.29 |

The classification threshold was selected using training out-of-fold predictions and a false-negative to false-positive cost ratio of 5:1.

The selected threshold is **0.14**. It is saved in `models/threshold.json` by `evaluate_final.py`, and both the API and `predict_new.py` read it from there, so they can never disagree.

Accuracy is low (0.52) on purpose: with a 5:1 cost for a missed no-show, the model flags most patients. PR-AUC (baseline 0.20, equal to the no-show rate) is the metric that matters here. The CV-to-test gap (0.3607 vs 0.3615) is tiny, so the tuning did not overfit.

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd appointment-noshow-predictor
```

Create a virtual environment:

```bash
python -m venv .venv
```

Install dependencies:

```bash
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Running the Project

Run the scripts from the project root in this order:

```bash
python src/etl/inspect_data.py
python src/etl/clean_data.py
python src/features/build_features.py
python src/etl/validate_features.py
python src/models/prepare_split.py
python src/models/train_baseline.py
python src/models/train_logistic.py
python src/models/train_random_forest.py
python src/evaluation/evaluate_final.py
python src/models/predict_new.py
```

Run automated tests:

```bash
python -m pytest tests/ -v
```

**Note:** The raw and processed datasets are git-ignored; download the raw file from Kaggle. The trained Random Forest pipeline and `models/threshold.json` are committed so the API runs out of the box.

Start the web app and API:

```bash
python -m uvicorn api.index:app --reload
```

Then open http://127.0.0.1:8000.


## Project Structure

```text
appointment-noshow-predictor/
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── outputs/
├── src/
│   ├── etl/
│   ├── features/
│   ├── models/
│   └── evaluation/
├── tests/
├── requirements.txt
├── requirements-lock.txt
├── README.md
└── .gitignore
```

## Testing

The project includes an automated test that verifies the saved model can be loaded and produces a valid probability for a new appointment record.

Run tests using:

```bash
python -m pytest tests/ -v
```

## Limitations

- Model performance depends on the dataset and its historical patterns.
- Both hyperparameter grids are small (8 and 10 combinations) and exhaustive, and the best Random Forest `max_depth` (15) sits at the edge of its range, so a wider search might do slightly better.
- The selected classification threshold reflects an assumed cost ratio, not a measured healthcare operating cost.
- Predictions are decision-support estimates, not guarantees of patient attendance.

## Project Status

Core machine learning workflow, final evaluation, saved-model prediction, and automated prediction test completed.
