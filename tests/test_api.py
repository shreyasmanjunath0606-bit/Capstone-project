import unittest
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

import app
from src.predict import MODEL_VERSION, RISK_THRESHOLD, ROOT, predict_one


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = cls.enterClassContext(TestClient(app.app))
        orders = pd.read_csv(ROOT / "data/processed/orders_clean.csv", nrows=1)
        cls.order = orders.iloc[0].to_dict()

    def setUp(self):
        self.enterContext(patch.dict(app.sessions, clear=True))

    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok", "model_version": MODEL_VERSION})

    def test_cleaned_row_matches_saved_model(self):
        probability = predict_one(self.order)
        response = self.client.post("/predict-risk", json=self.order)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "risk_probability": probability,
            "threshold": RISK_THRESHOLD,
            "flag": probability >= RISK_THRESHOLD,
        })

    def test_threshold_is_inclusive_and_target_is_excluded(self):
        with patch("app.predict_one", side_effect=[RISK_THRESHOLD, 0.0]) as predict:
            for expected in (True, False):
                result = self.client.post("/predict-risk", json=self.order)
                self.assertIs(result.json()["flag"], expected)
                self.assertNotIn("refund_requested", predict.call_args.args[0])

    def test_unknown_customer(self):
        response = self.client.post("/predict-risk", json=dict(self.order, customer_id="C9999"))
        self.assertEqual(response.status_code, 422)
        self.assertIn("customer_id", response.json()["detail"])

    def test_invalid_orders_are_rejected_before_prediction(self):
        with patch("app.predict_one") as predict:
            for key, value in [
                ("customer_id", " "), ("order_date", "2026-02-30"), ("order_date", 0),
                ("order_hour", 24), ("payment_mode", "unknown"), ("items_count", 0),
                ("promised_eta_min", 0), ("restaurant_rating", 6), ("items_count", True),
                ("is_high_value_order", "false"), ("customer_tenure_days", -1),
            ]:
                with self.subTest(field=key):
                    order = {**self.order, key: value}
                    response = self.client.post("/predict-risk", json=order)
                    self.assertEqual(response.status_code, 422)
                    self.assertIn(key, response.json()["detail"][0]["loc"])
            order = self.order.copy()
            del order["customer_id"]
            self.assertEqual(self.client.post("/predict-risk", json=order).status_code, 422)
            predict.assert_not_called()

    def test_triage(self):
        with patch("app.classify_ticket", return_value=("late_delivery", 0.95)) as classify:
            response = self.client.post("/triage", json={"text": "My order is late."})
            classify.assert_called_once_with("My order is late.")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {"category": "late_delivery", "confidence": 0.95})

    def test_invalid_text_and_session(self):
        for path, payload in [
            ("/triage", {"text": "  "}), ("/triage", {"text": 12}),
            ("/ask", {"message": "hi"}), ("/ask", {"session_id": " ", "message": "hi"}),
            ("/ask", {"session_id": "demo", "message": "\t"}),
        ]:
            with self.subTest(payload=payload):
                self.assertEqual(self.client.post(path, json=payload).status_code, 422)
        self.assertFalse(app.sessions)

    def test_invalid_json_and_nonfinite_inputs(self):
        for body in ('{"text":', '{"text":1e999}'):
            response = self.client.post("/triage", content=body,
                                        headers={"Content-Type": "application/json"})
            self.assertEqual(response.status_code, 422)
            self.assertTrue(response.json()["detail"])

    def test_agent_memory_and_trace(self):
        self.enterContext(patch("src.agent.classify_ticket", return_value=("food_quality", 0.9)))
        self.enterContext(patch("src.memory._encoder")).return_value.encode.return_value = [1, 0]
        self.client.post("/ask", json={"session_id": "a", "message": "I am Riya from Jaipur."})
        for session_id, expected in (("b", "don't have"), ("a", "Riya")):
            response = self.client.post("/ask", json={"session_id": session_id,
                                                      "message": "What is my name?"})
            self.assertEqual(response.status_code, 200)
            self.assertIn(expected, response.json()["answer"])
            self.assertEqual(response.json()["trace"][0]["action"], "recall")

    def test_agent_order_errors_keep_the_trace(self):
        for message, status in (("Check ORD123", 422), ("Check ORD999999", 404)):
            response = self.client.post("/ask", json={"session_id": "a", "message": message})
            self.assertEqual(response.status_code, status)
            self.assertTrue(response.json()["answer"])
            self.assertEqual(len(response.json()["trace"]), 1)
