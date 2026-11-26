# Predicting Diabetes from Routine Health Data

**Live app:** 
https://sugarsweet.streamlit.app/

A machine-learning project that predicts whether a patient has diabetes from demographics,
body measurements, routine blood tests, family history, health conditions and lifestyle.

## Data
~100,000 patient records × 209 columns (`data/diabetes_large_dataset.csv.gz`).
Target: diabetes yes/no (28% prevalence). Columns that leak the answer (diabetes medication,
complications, composite risk scores) were removed, leaving 54 screening features.

## Approach
- Four models: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting
- Hyperparameters tuned with `RandomizedSearchCV` (3-fold stratified CV, ROC AUC)
- Evaluated on a 20% held-out test set

## Results
| Model | Test ROC AUC |
|---|---|
| Gradient Boosting | 0.803 |
| Logistic Regression | 0.803 |
| Random Forest | 0.799 |
| Decision Tree | 0.780 |

Top predictors: age, fasting glucose, family history of diabetes and BMI.

## App tabs
1. **Executive summary**: plain-English overview
2. **Descriptive analytics**: interactive charts with captions
3. **Model performance**: comparison table and chart, ROC curves, best hyperparameters
4. **Interactive prediction**: choose a model, set key features, get a live prediction

## Repository
| Path | Contents |
|---|---|
| `notebook.ipynb` | Data prep, EDA, model training and evaluation |
| `app.py` | Streamlit app (loads saved models; does not retrain) |
| `models/` | Saved model pipelines (`.joblib`), metadata and feature importance |
| `data/` | Compressed dataset and a 15k-row sample used by the app |
| `requirements.txt` | Python packages for the app |

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

*Student project for learning purposes, not a medical tool.*