"""Smoke tests for preprocessing and the exported model.

Run from the project root after installing requirements.txt:

    python -m unittest discover -s tests -v
"""

import unittest

from model.predict import inference
from model.preprocess import FEATURE_COLUMNS, prepare_input

SAMPLE_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": "0",
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85,
}


class InferenceSmokeTests(unittest.TestCase):
    def test_prepare_input_preserves_feature_order(self):
        prepared = prepare_input(SAMPLE_CUSTOMER)
        self.assertEqual(list(prepared.columns), FEATURE_COLUMNS)
        self.assertEqual(len(prepared), 1)

    def test_inference_returns_probability_and_label(self):
        result = inference(SAMPLE_CUSTOMER, threshold=0.5)
        self.assertIn(result["prediction"], (0, 1))
        self.assertIn(result["label"], ("Churn", "No Churn"))
        self.assertGreaterEqual(result["churn_probability"], 0.0)
        self.assertLessEqual(result["churn_probability"], 1.0)

    def test_invalid_threshold_is_rejected(self):
        with self.assertRaises(ValueError):
            inference(SAMPLE_CUSTOMER, threshold=1.5)


if __name__ == "__main__":
    unittest.main()
