"""Train, compare, tune and export the Customer Churn model.

Run from the project root:

    python train.py

The Telco Customer Churn dataset (IBM) is downloaded automatically to
``data/Telco-Customer-Churn.csv`` if it is not already there.

Methodology notes (also covered in the notebook):
- The train/test split happens BEFORE any fitting (imputer, scaler,
  encoder, SMOTE), so nothing about the test set leaks into training.
- SMOTE and class weighting are applied to the training data only.
- Hyperparameter tuning uses 5-fold cross-validation on the training
  set only; the test set is used once, for final evaluation.
- Recall is the primary metric (missing a churner costs more than a
  false alarm), tracked alongside Precision, F1 and ROC-AUC.
"""

from __future__ import annotations

import json
import shutil
import urllib.request
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from model.preprocess import (
    FEATURE_COLUMNS,
    TARGET,
    build_preprocessor,
    clean_dataframe,
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "Telco-Customer-Churn.csv"
DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
MODEL_PATH = ROOT / "model" / "churn_model.pkl"
FEATURES_PATH = ROOT / "model" / "feature_columns.json"
REPORTS_DIR = ROOT / "reports"
RANDOM_STATE = 42


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading dataset to {DATA_PATH} ...")
        with urllib.request.urlopen(DATA_URL, timeout=60) as response:
            with DATA_PATH.open("wb") as output:
                shutil.copyfileobj(response, output)
    df = pd.read_csv(DATA_PATH)
    print(f"Dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return clean_dataframe(df)


def make_charts(df: pd.DataFrame) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Class distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(data=df, x=TARGET, ax=ax)
    ax.set_title("Churn class distribution")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "01_churn_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Tenure distribution by churn
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(data=df, x="tenure", hue=TARGET, bins=30, kde=True, ax=ax)
    ax.set_title("Tenure distribution by churn")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "02_tenure_by_churn.png", dpi=150)
    plt.close(fig)

    # 3. Monthly charges by churn
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.boxplot(data=df, x=TARGET, y="MonthlyCharges", ax=ax)
    ax.set_title("Monthly charges by churn")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "03_monthly_charges_by_churn.png", dpi=150)
    plt.close(fig)

    # 4. Churn rate by contract type
    fig, ax = plt.subplots(figsize=(7, 4))
    rates = (
        df.assign(churned=(df[TARGET] == "Yes").astype(int))
        .groupby("Contract")["churned"]
        .mean()
        .sort_values(ascending=False)
    )
    sns.barplot(x=rates.index, y=rates.values, ax=ax)
    ax.set_ylabel("Churn rate")
    ax.set_title("Churn rate by contract type")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "04_churn_rate_by_contract.png", dpi=150)
    plt.close(fig)

    # 5. Churn rate by internet service and payment method
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    tmp = df.assign(churned=(df[TARGET] == "Yes").astype(int))
    for ax, col in zip(axes, ["InternetService", "PaymentMethod"]):
        rates = tmp.groupby(col)["churned"].mean().sort_values(ascending=False)
        sns.barplot(x=rates.values, y=rates.index, ax=ax)
        ax.set_xlabel("Churn rate")
        ax.set_title(f"Churn rate by {col}")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "05_churn_rate_by_service_payment.png", dpi=150)
    plt.close(fig)

    print(f"Saved 5 charts to {REPORTS_DIR}")


def evaluate(name: str, model, X_test, y_test) -> dict:
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    row = {
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba),
    }
    print(
        f"{name:38s} acc={row['accuracy']:.3f} prec={row['precision']:.3f} "
        f"rec={row['recall']:.3f} f1={row['f1']:.3f} auc={row['roc_auc']:.3f}"
    )
    return row


def candidate_models() -> dict:
    return {
        "Logistic Regression (baseline)": Pipeline(
            [
                ("preprocess", build_preprocessor()),
                ("model", LogisticRegression(max_iter=1000)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("preprocess", build_preprocessor()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
                    ),
                ),
            ]
        ),
        "Logistic Regression (class_weight)": Pipeline(
            [
                ("preprocess", build_preprocessor()),
                (
                    "model",
                    LogisticRegression(max_iter=1000, class_weight="balanced"),
                ),
            ]
        ),
        "Random Forest (class_weight)": Pipeline(
            [
                ("preprocess", build_preprocessor()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        class_weight="balanced_subsample",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Logistic Regression (SMOTE)": ImbPipeline(
            [
                ("preprocess", build_preprocessor()),
                ("smote", SMOTE(random_state=RANDOM_STATE)),
                ("model", LogisticRegression(max_iter=1000)),
            ]
        ),
        "Random Forest (SMOTE)": ImbPipeline(
            [
                ("preprocess", build_preprocessor()),
                ("smote", SMOTE(random_state=RANDOM_STATE)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
                    ),
                ),
            ]
        ),
    }


def main() -> None:
    df = load_data()
    make_charts(df)

    X = df[FEATURE_COLUMNS]
    y = (df[TARGET] == "Yes").astype(int)
    print(f"Churn rate: {y.mean():.1%}")

    # Split FIRST, before fitting anything, to avoid data leakage.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    results = []
    fitted = {}
    for name, model in candidate_models().items():
        model.fit(X_train, y_train)
        fitted[name] = model
        results.append(evaluate(name, model, X_test, y_test))

    # --- Hyperparameter tuning: 5-fold CV on the TRAIN set only ---
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    lr_grid = GridSearchCV(
        Pipeline(
            [
                ("preprocess", build_preprocessor()),
                (
                    "model",
                    LogisticRegression(max_iter=1000, class_weight="balanced"),
                ),
            ]
        ),
        param_grid={"model__C": [0.01, 0.1, 1.0, 10.0]},
        scoring="f1",
        cv=cv,
        n_jobs=-1,
    )
    lr_grid.fit(X_train, y_train)
    print(f"\nBest LR params: {lr_grid.best_params_} (CV F1={lr_grid.best_score_:.3f})")
    results.append(
        evaluate("Logistic Regression (tuned)", lr_grid.best_estimator_, X_test, y_test)
    )

    rf_grid = GridSearchCV(
        Pipeline(
            [
                ("preprocess", build_preprocessor()),
                (
                    "model",
                    RandomForestClassifier(
                        class_weight="balanced_subsample",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        param_grid={
            "model__n_estimators": [200, 300],
            "model__max_depth": [None, 10, 20],
            "model__min_samples_leaf": [1, 2, 4],
        },
        scoring="f1",
        cv=cv,
        n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)
    print(f"Best RF params: {rf_grid.best_params_} (CV F1={rf_grid.best_score_:.3f})")
    results.append(
        evaluate("Random Forest (tuned)", rf_grid.best_estimator_, X_test, y_test)
    )

    # --- Final model choice ---
    # Chosen by cross-validated F1 on the training set (Recall is the
    # priority, but F1 guards against flooding the retention team with
    # false alarms). The test set is only used to report final metrics.
    if lr_grid.best_score_ >= rf_grid.best_score_:
        final_model, final_name = lr_grid.best_estimator_, "Logistic Regression (tuned)"
        best_params = {k: str(v) for k, v in lr_grid.best_params_.items()}
    else:
        final_model, final_name = rf_grid.best_estimator_, "Random Forest (tuned)"
        best_params = {k: str(v) for k, v in rf_grid.best_params_.items()}

    final_metrics = evaluate(f"FINAL: {final_name}", final_model, X_test, y_test)
    cm = confusion_matrix(y_test, final_model.predict(X_test))
    print(f"Confusion matrix (rows=actual, cols=predicted):\n{cm}")

    # Keep train.py able to regenerate every chart used by the app,
    # including the confusion-matrix chart previously made only in the
    # notebook.
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax,
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"],
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix — {final_name}")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "06_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # --- Export ---
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODEL_PATH)
    FEATURES_PATH.write_text(json.dumps(FEATURE_COLUMNS, indent=2))

    comparison = pd.DataFrame(results).sort_values("f1", ascending=False)
    comparison.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    summary = {
        "final_model": final_name,
        "best_params": best_params,
        "cv_f1": max(lr_grid.best_score_, rf_grid.best_score_),
        "test_metrics": {k: float(v) for k, v in final_metrics.items() if k != "model"},
        "confusion_matrix": cm.tolist(),
        "dataset_rows": int(df.shape[0]),
        "dataset_columns": int(df.shape[1]),
        "churn_rate": float(y.mean()),
    }
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"\nExported {MODEL_PATH} and {FEATURES_PATH}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
