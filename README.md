# Appointment No-Show Predictor

A machine learning application that predicts whether a patient is likely to miss a scheduled medical appointment. It helps healthcare providers identify potentially missed appointments and improve appointment management.

## 1. Project Overview

This project uses the **Medical Appointment No Shows** dataset from Kaggle and implements a complete machine learning workflow, including data inspection, preprocessing, feature engineering, model training, hyperparameter tuning, evaluation, and live predictions.

## 2. Dataset Information

- **Source:** Kaggle, Medical Appointment No Shows
- **Original records:** 110,527
- **Records after cleaning:** 110,521
- **Target variable:** `NoShow`
- **Class 0:** Patient attended the appointment.
- **Class 1:** Patient missed the appointment.

The raw dataset is not included in this repository. Download `KaggleV2-May-2016.csv` from Kaggle and place it inside `data/raw/`.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas & NumPy | Data processing and analysis |
| Scikit-learn | Machine learning and evaluation |
| Matplotlib & Seaborn | Data visualization |
| Joblib | Model serialization |
| FastAPI | Prediction API |
| Pytest | Automated testing |
| HTML, CSS & JavaScript | Frontend interface |

## 4. Machine Learning Workflow

The project follows these steps:

1. Inspect and understand the original dataset.
2. Clean invalid records and appointment dates.
3. Perform feature engineering.
4. Split data using patient-group-aware stratification.
5. Build preprocessing pipelines using `ColumnTransformer`.
6. Train a baseline Dummy Classifier.
7. Tune Logistic Regression and Random Forest using cross-validation.
8. Evaluate the selected model on an untouched test set.
9. Save and reload the trained machine learning pipeline.
10. Generate predictions for new appointment records.

## 5. Model Performance

Random Forest achieved the best cross-validation performance among the evaluated models.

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

### Classification Threshold

The selected classification threshold is **0.14**, based on a false-negative to false-positive cost ratio of 5:1.

The threshold is saved in `models/threshold.json` by `evaluate_final.py`. Both the API and `predict_new.py` read the same configuration to maintain consistent prediction behavior.

### Understanding the Results

- **PR-AUC:** Measures the balance between precision and recall.
- **ROC-AUC:** Measures the model's ability to distinguish between the two classes.
- **Recall:** Indicates how many actual no-show appointments are identified.
- **Precision:** Indicates how many predicted no-shows are actually no-shows.
- **Accuracy:** Represents the overall proportion of correct predictions.

The accuracy is relatively low because the selected threshold prioritizes identifying potential no-shows. PR-AUC is particularly important for this imbalanced classification problem.

The cross-validation and test PR-AUC scores (0.3607 and 0.3615) are very close.

## 6. Installation and Setup

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd appointment-noshow-predictor
```

Create a virtual environment:

```bash
python -m venv .venv
```

Install the required dependencies:

```bash
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 7. Running the Project

Run the following scripts from the project root in the specified order:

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

### Run Automated Tests

```bash
python -m pytest tests/ -v
```

### Start the API and Web Application

```bash
python -m uvicorn api.index:app --reload
```

Open the following address in your browser:

http://127.0.0.1:8000

**Dataset note:** Raw and processed datasets are Git-ignored. Download the original dataset from Kaggle before running the complete pipeline.

The trained Random Forest pipeline and `models/threshold.json` are committed to the repository, allowing the API to run without retraining the model.

## 8. Project Structure

```text
appointment-noshow-predictor/
│
├── api/
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
├── outputs/
├── public/
│
├── src/
│   ├── etl/
│   ├── features/
│   ├── models/
│   └── evaluation/
│
├── tests/
├── requirements.txt
├── requirements-lock.txt
├── README.md
└── .gitignore
```

## 9. Testing

The project includes an automated test that checks whether the saved machine learning model loads correctly and produces a valid probability for a new appointment record.

Execute the tests using:

```bash
python -m pytest tests/ -v
```

## 10. Project Limitations

- Model performance depends on the dataset and its historical patterns.
- Both hyperparameter grids are relatively small (8 and 10 combinations).
- The best Random Forest `max_depth` (15) is at the edge of its search range.
- The selected classification threshold reflects an assumed cost ratio rather than a measured healthcare operating cost.
- Predictions are decision-support estimates and do not guarantee patient attendance.

## 11. Project Status

**Core development completed.**

- Data inspection and preprocessing
- Feature engineering and validation
- Model training and hyperparameter tuning
- Final model evaluation
- Saved-model prediction
- FastAPI integration
- Frontend interface
- Automated prediction testing

The project provides an end-to-end machine learning workflow for identifying appointments that may result in patient no-shows.