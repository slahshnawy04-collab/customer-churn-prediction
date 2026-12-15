"""Shared preprocessing for training and inference.

This module is the single source of truth for the feature list and the
preprocessing steps, so the notebook, the training script and the
Streamlit app all prepare data in exactly the same way.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Churn"
ID_COLUMN = "customerID"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]

CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

FEATURE_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Fix known data-quality issues in the raw Telco dataset.

    ``TotalCharges`` is stored as text and contains blank strings for
    customers with ``tenure == 0``; converting with ``errors="coerce"``
    turns those blanks into NaN, which the pipeline imputes with the
    training-set median. ``SeniorCitizen`` is 0/1 in the raw file and is
    treated as a categorical feature.
    """
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)
    return df


def build_preprocessor() -> ColumnTransformer:
    """Preprocessing fitted on the training set only.

    Numeric: median imputation + standard scaling.
    Categorical: most-frequent imputation + one-hot encoding
    (``handle_unknown="ignore"`` so unseen categories at inference time
    do not crash the app).
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def prepare_input(data) -> pd.DataFrame:
    """Turn one customer (dict) or many (DataFrame) into model-ready input.

    Guarantees the exact column set/order and dtypes the trained pipeline
    expects, regardless of how the caller built the input.
    """
    if isinstance(data, dict):
        df = pd.DataFrame([data])
    else:
        df = pd.DataFrame(data).copy()

    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    df = clean_dataframe(df[FEATURE_COLUMNS])
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # TotalCharges may legitimately be blank/NaN in the source data and
    # is median-imputed by the fitted pipeline. Negative billing/tenure
    # values, however, are invalid customer inputs.
    for col in NUMERIC_FEATURES:
        if (df[col].dropna() < 0).any():
            raise ValueError(f"{col} cannot be negative")
    return df
