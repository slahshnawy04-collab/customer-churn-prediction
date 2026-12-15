# Customer Churn Prediction

## Live Demo

Try the live Streamlit app: https://slahshnawy-churn-prediction.streamlit.app/

GitHub repository: https://github.com/slahshnawy04-collab/customer-churn-prediction

Machine-learning course graduation project: predicting whether a telecom
customer will churn, using the IBM Telco Customer Churn dataset, with a
Jupyter notebook for the analysis/modeling and a Streamlit app for
interactive prediction.

## Dataset

- **Source:** IBM Telco Customer Churn
  (<https://github.com/IBM/telco-customer-churn-on-icp4d>)
- **Size:** 7,043 customers × 21 columns (19 features + `customerID` + `Churn`)
- **Target:** `Churn` (Yes/No), churn rate ≈ **26.5%** — an imbalanced problem
- The notebook and `train.py` download the CSV automatically to
  `data/Telco-Customer-Churn.csv` if it is missing.

## Approach

1. **EDA** — class distribution and churn relationships with tenure,
   monthly charges, contract type, internet service and payment method
   (charts in `reports/`).
2. **Preprocessing** — blank `TotalCharges` values become NaN and are
   median-imputed; numeric features are standard-scaled; categorical
   features are one-hot encoded. All of this lives in one shared module,
   `model/preprocess.py`, used by training, the notebook and the app.
3. **Train/test split first** (80/20, stratified) — before fitting the
   imputer/scaler/encoder — to prevent data leakage.
4. **Models compared:** Logistic Regression (baseline) and Random Forest,
   each plain, with `class_weight` balancing, and with SMOTE
   (training data only).
5. **Hyperparameter tuning:** `GridSearchCV`, 5-fold stratified
   cross-validation on the training set only, scored by F1.
6. **Final model:** the tuned model with the better cross-validated F1,
   exported as a complete pipeline to `model/churn_model.pkl` with
   `model/feature_columns.json`.

**Why Recall first?** Predicting "No Churn" for everyone already gives
~73% accuracy while catching zero churners. Missing a customer who is
about to leave (false negative) costs more than a false alarm, so Recall
is the primary metric, tracked with Precision, F1 and ROC-AUC.

## Results (held-out test set, 1,409 customers)

Final model: **Random Forest (tuned)** —
`n_estimators=300`, `max_depth=10`, `min_samples_leaf=4`,
`class_weight="balanced_subsample"` (CV F1 = 0.632).

| Metric | Score |
| --- | --- |
| Accuracy | 0.762 |
| Precision | 0.538 |
| Recall | 0.746 |
| F1 | 0.625 |
| ROC-AUC | 0.841 |

Confusion matrix: TN=795, FP=240, FN=95, TP=279.
Full comparison of all candidate models: `reports/model_comparison.csv`;
machine-readable summary: `reports/metrics.json`.

For comparison, the plain Logistic Regression baseline reached higher
accuracy (0.806) but much lower recall (0.559) — it misses almost half of
the customers who actually churn. Handling the imbalance trades some
precision for substantially higher recall, which is the right trade for
retention.

## Project structure

```
├── app.py                          # Streamlit app
├── train.py                        # Train / tune / evaluate / export
├── notebooks/
│   └── customer_churn.ipynb        # Full analysis notebook (executed)
├── model/
│   ├── preprocess.py               # Shared preprocessing (single source of truth)
│   ├── predict.py                  # inference(data) -> prediction + probability
│   ├── churn_model.pkl             # Exported pipeline (generated)
│   └── feature_columns.json        # Feature list/order (generated)
├── data/                           # Dataset CSV (downloaded automatically)
├── reports/                        # Charts, model_comparison.csv, metrics.json
├── tests/
│   └── test_inference.py           # Preprocessing/model smoke tests
├── .streamlit/
│   └── config.toml                 # App theme/server configuration
├── PROJECT_AUDIT_AR.md             # Review, fixes and remaining manual steps
├── DISCUSSION_ANSWERS_AR.md        # Discussion Q&A (Arabic)
├── CONTRIBUTIONS.md                # Team contributions
├── requirements.txt
└── .gitignore
```

## Streamlit application

The app contains three tabs:

- **Dashboard** — dataset summary, final-model metrics, churn charts
  and key insights calculated from the historical dataset.
- **Predict** — customer information form, adjustable decision
  threshold, churn prediction and churn probability.
- **Model performance** — held-out metrics, confusion matrix, model
  comparison table/chart and supporting charts.

All dashboard figures come from the saved files in `reports/`; the app
does not invent or recalculate test results.

## How to run

Use **Python 3.12** for the pinned dependency versions.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Retrain the model — downloads the data, saves charts,
#    compares/tunes models and exports model/churn_model.pkl
python train.py

# 4. Run the smoke tests
python -m unittest discover -s tests -v

# 5. Run the Streamlit app
streamlit run app.py
```

To explore the analysis instead, open `notebooks/customer_churn.ipynb`
in Jupyter and run all cells.

## Deployment (Streamlit Community Cloud)

The project is prepared for deployment, but it is **not deployed until
the team completes these steps**:

1. Fill in `CONTRIBUTIONS.md` with the real team details.
2. Create a GitHub repository and push the project. Confirm that these
   deployment files are included in the commit:
   - `app.py`
   - `requirements.txt`
   - `model/churn_model.pkl`
   - `model/feature_columns.json`
   - `model/preprocess.py`
   - `model/predict.py`
   - `reports/metrics.json`
   - `reports/model_comparison.csv`
   - the chart PNG files in `reports/`
   - `.streamlit/config.toml`

   The trained model is intentionally not gitignored, because the app
   needs it on Streamlit Cloud. The local dataset CSV remains ignored;
   `train.py` downloads it when retraining.
3. On [share.streamlit.io](https://share.streamlit.io), create an app
   from the GitHub repository and branch.
4. Set the main file path to `app.py`.
5. In the app's advanced settings, select **Python 3.12** so the pinned
   `scikit-learn`/`joblib` versions match the exported model.
6. Deploy, open the app, run one prediction, and check all three tabs.
7. Add the real deployed demo link here after that check succeeds:

   `Demo: <add Streamlit Cloud URL after deployment>`

## Team

See [CONTRIBUTIONS.md](CONTRIBUTIONS.md).
