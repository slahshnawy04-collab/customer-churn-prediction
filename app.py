"""Streamlit app: Customer Churn Prediction dashboard and inference.

Run from the project root:

    streamlit run app.py

The dashboard reads only the project's real, saved outputs
(``reports/metrics.json``, ``reports/model_comparison.csv`` and the
charts in ``reports/``). Prediction goes through
``model.predict.inference``, which uses the same preprocessing pipeline
that was fitted during training.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from model.predict import inference

ROOT = Path(__file__).resolve().parent
REPORTS_DIR = ROOT / "reports"
METRICS_PATH = REPORTS_DIR / "metrics.json"
COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"

YES_NO = ["Yes", "No"]
ADDON_OPTIONS = ["Yes", "No", "No internet service"]

# Verified from data/Telco-Customer-Churn.csv (7,043 rows). These are
# descriptive associations in the historical data, not causal claims.
KEY_INSIGHTS = [
    "Month-to-month customers churned at 42.7%, compared with 2.8% for "
    "two-year contracts.",
    "Fiber-optic customers churned at 41.9%, compared with 19.0% for DSL "
    "and 7.4% for customers without internet service.",
    "Electronic-check customers churned at 45.3%, the highest rate among "
    "payment methods.",
    "Median tenure was 10 months for churned customers and 38 months for "
    "customers who stayed.",
    "Median monthly charges were 79.65 for churned customers and 64.43 "
    "for customers who stayed.",
]


@st.cache_data
def load_metrics() -> dict:
    if not METRICS_PATH.exists():
        return {}
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_comparison() -> pd.DataFrame:
    if not COMPARISON_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(COMPARISON_PATH)


def show_chart(filename: str, caption: str) -> None:
    path = REPORTS_DIR / filename
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.info(f"Chart not found: reports/{filename}. Run `python train.py`.")


def metric_cards(metrics: dict) -> None:
    test_metrics = metrics.get("test_metrics", {})
    if not test_metrics:
        st.warning("Saved test metrics were not found in reports/metrics.json.")
        return

    columns = st.columns(5)
    labels = [
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1"),
        ("roc_auc", "ROC-AUC"),
    ]
    for column, (key, label) in zip(columns, labels):
        value = test_metrics.get(key)
        column.metric(label, f"{value:.3f}" if value is not None else "—")


def dashboard_tab(metrics: dict) -> None:
    st.subheader("Dashboard")
    st.write(
        "This project predicts whether a telecom customer is likely to "
        "churn so the retention team can act before the customer leaves."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Customers in dataset", "7,043")
    col2.metric("Historical churn rate", "26.5%")
    col3.metric("Held-out test customers", "1,409")
    col4.metric("Final model", metrics.get("final_model", "—"))

    st.markdown("#### Final-model performance (held-out test set)")
    metric_cards(metrics)
    st.caption(
        "Recall is emphasised because missing a customer who is about to "
        "leave is usually more costly than a false alarm."
    )

    left, right = st.columns(2)
    with left:
        show_chart("01_churn_distribution.png", "Churn class distribution")
        show_chart("04_churn_rate_by_contract.png", "Churn rate by contract")
    with right:
        show_chart("02_tenure_by_churn.png", "Tenure distribution by churn")
        show_chart(
            "05_churn_rate_by_service_payment.png",
            "Churn rate by internet service and payment method",
        )

    st.markdown("#### Key insights")
    for insight in KEY_INSIGHTS:
        st.markdown(f"- {insight}")
    st.caption("Insights describe associations in the historical dataset.")


def customer_form() -> tuple[dict, float]:
    st.subheader("Customer information")
    st.write("Enter one customer's details, then click **Predict churn**.")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("##### Profile")
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", YES_NO)
        dependents = st.selectbox("Dependents", YES_NO)
        tenure = st.slider("Tenure (months)", 0, 72, 12)

    with col2:
        st.markdown("##### Services")
        phone = st.selectbox("Phone service", YES_NO)
        multiple_options = (
            ["No phone service"] if phone == "No" else ["Yes", "No"]
        )
        multiple = st.selectbox("Multiple lines", multiple_options)
        internet = st.selectbox(
            "Internet service", ["DSL", "Fiber optic", "No"]
        )
        addon_options = (
            ["No internet service"] if internet == "No" else ["Yes", "No"]
        )
        online_security = st.selectbox("Online security", addon_options)
        online_backup = st.selectbox("Online backup", addon_options)
        device_protection = st.selectbox("Device protection", addon_options)
        tech_support = st.selectbox("Tech support", addon_options)
        streaming_tv = st.selectbox("Streaming TV", addon_options)
        streaming_movies = st.selectbox("Streaming movies", addon_options)

    with col3:
        st.markdown("##### Contract and billing")
        contract = st.selectbox(
            "Contract", ["Month-to-month", "One year", "Two year"]
        )
        paperless = st.selectbox("Paperless billing", YES_NO)
        payment = st.selectbox(
            "Payment method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly = st.number_input(
            "Monthly charges",
            min_value=0.0,
            max_value=200.0,
            value=70.0,
            step=0.5,
        )
        suggested_total = float(tenure * monthly)
        total = st.number_input(
            "Total charges",
            min_value=0.0,
            max_value=10000.0,
            value=suggested_total,
            step=1.0,
            help="Defaults to tenure × monthly charges; edit if the real "
            "billing total is different.",
        )
        threshold = st.slider(
            "Decision threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help="Lower values catch more potential churners but create "
            "more false alarms.",
        )

    customer = {
        "gender": gender,
        "SeniorCitizen": "1" if senior == "Yes" else "0",
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
    }
    return customer, threshold


def prediction_tab() -> None:
    customer, threshold = customer_form()

    if st.button("Predict churn", type="primary", use_container_width=True):
        try:
            st.session_state["prediction_result"] = inference(
                customer, threshold=threshold
            )
            st.session_state["prediction_customer"] = customer
        except FileNotFoundError as exc:
            st.error(str(exc))
        except Exception as exc:  # Keep the UI usable and explain failure.
            st.error(f"Prediction could not be completed: {exc}")

    result = st.session_state.get("prediction_result")
    if not result:
        return

    probability = result["churn_probability"]
    st.divider()
    st.subheader("Prediction result")

    col1, col2, col3 = st.columns(3)
    col1.metric("Prediction", result["label"])
    col2.metric("Churn probability", f"{probability:.1%}")
    col3.metric("Threshold used", f"{result['threshold']:.0%}")
    st.progress(probability)

    if result["prediction"] == 1:
        st.error(
            "⚠️ **High churn risk.** Consider contacting this customer "
            "with a suitable retention offer."
        )
    else:
        st.success(
            "✅ **Low churn risk** at the selected threshold. Continue "
            "normal service and monitoring."
        )

    with st.expander("Customer details used for this prediction"):
        saved_customer = st.session_state.get("prediction_customer", {})
        st.dataframe(
            pd.DataFrame(
                [
                    {"Feature": key, "Value": str(value)}
                    for key, value in saved_customer.items()
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )


def performance_tab(metrics: dict, comparison: pd.DataFrame) -> None:
    st.subheader("Model performance")
    st.write(f"**Final model:** {metrics.get('final_model', '—')}")
    metric_cards(metrics)

    left, right = st.columns(2)
    with left:
        show_chart("06_confusion_matrix.png", "Confusion matrix — final model")
    with right:
        show_chart(
            "03_monthly_charges_by_churn.png",
            "Monthly charges by churn",
        )
        confusion = metrics.get("confusion_matrix")
        if confusion:
            st.markdown("#### Confusion matrix values")
            st.dataframe(
                pd.DataFrame(
                    confusion,
                    index=["Actual No Churn", "Actual Churn"],
                    columns=["Predicted No Churn", "Predicted Churn"],
                ),
                use_container_width=True,
            )

    st.markdown("#### Model comparison (held-out test set)")
    if comparison.empty:
        st.warning("reports/model_comparison.csv was not found.")
        return

    display = comparison.copy()
    for column in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        if column in display:
            display[column] = display[column].round(3)
    st.dataframe(display, hide_index=True, use_container_width=True)

    chart_data = comparison.set_index("model")[
        ["accuracy", "precision", "recall", "f1", "roc_auc"]
    ]
    st.bar_chart(chart_data)
    st.caption(
        "The final model was selected by 5-fold cross-validated F1 on the "
        "training set; the table above reports held-out test performance."
    )


def main() -> None:
    st.set_page_config(
        page_title="Customer Churn Prediction",
        page_icon="📉",
        layout="wide",
    )

    metrics = load_metrics()
    comparison = load_comparison()

    with st.sidebar:
        st.header("📉 Churn Prediction")
        st.write(
            "Logistic Regression and Random Forest were compared with "
            "class weighting and SMOTE. The exported pipeline includes "
            "the fitted preprocessing steps."
        )
        st.metric("Final model", metrics.get("final_model", "—"))
        recall = metrics.get("test_metrics", {}).get("recall")
        if recall is not None:
            st.metric("Test recall", f"{recall:.3f}")
        st.caption(
            "Use the Predict tab for one customer. Dashboard and "
            "performance figures come from the saved project reports."
        )

    st.title("Customer Churn Prediction")
    st.caption(
        "Machine-learning graduation project • IBM Telco Customer Churn dataset"
    )

    dashboard, predict, performance = st.tabs(
        ["Dashboard", "Predict", "Model performance"]
    )
    with dashboard:
        dashboard_tab(metrics)
    with predict:
        prediction_tab()
    with performance:
        performance_tab(metrics, comparison)


if __name__ == "__main__":
    main()
