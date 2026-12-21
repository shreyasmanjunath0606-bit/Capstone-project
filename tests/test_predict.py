import unittest
from io import StringIO
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.predict import ROOT, RISK_THRESHOLD, predict_batch, predict_one


class PredictionTests(unittest.TestCase):
    source = ROOT / "data" / "processed" / "orders_clean.csv"

    def test_twenty_orders_match_before_csv_serialization(self):
        sample = pd.read_csv(self.source).sample(20, random_state=42)
        expected = [predict_one(order) for order in sample.to_dict("records")]
        # Suppress the writer so rounding in the output file cannot affect this check.
        with patch.object(pd.DataFrame, "to_csv"):
            probabilities = predict_batch(self.source, StringIO())
        np.testing.assert_allclose(probabilities[sample.index], expected, rtol=0, atol=1e-9)

    def test_batch_output_preserves_order_probabilities_and_flags(self):
        output = StringIO()
        probabilities = predict_batch(self.source, output)
        output.seek(0)
        scored = pd.read_csv(output)
        orders = pd.read_csv(self.source)
        self.assertEqual(probabilities.shape, (len(orders),))
        pd.testing.assert_frame_equal(scored[orders.columns], orders)
        np.testing.assert_allclose(scored.risk_probability, probabilities, rtol=0, atol=1e-6)
        np.testing.assert_array_equal(scored.predicted_risky, probabilities >= RISK_THRESHOLD)

    def test_header_only_batch(self):
        output = StringIO()
        probabilities = predict_batch(StringIO("order_id,customer_id\n"), output)
        self.assertEqual(probabilities.shape, (0,))
        output.seek(0)
        self.assertEqual(list(pd.read_csv(output)), [
            "order_id", "customer_id", "risk_probability", "predicted_risky",
        ])
