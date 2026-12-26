"""Offline regression tests. Market fixtures are synthetic, not performance evidence."""

import base64
from datetime import date
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from uuid import uuid4

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd

from backend import main, market_data
from backend.errors import ResearchInputError
from backend.model import evaluate
from backend.quantum import reservoir


def candles(n=400, freq="min"):
    rng = np.random.default_rng(42)
    price = 100 * np.exp(np.cumsum(rng.normal(0, .002, n)))
    return pd.DataFrame(
        dict(open=price, close=price, high=price * 1.001,
             low=price * .999, volume=rng.uniform(1, 10, n)),
        index=pd.date_range("2025-01-01", periods=n, freq=freq, tz="UTC", name="time"),
    )


class CandleTests(unittest.TestCase):
    def test_full_archive_microseconds_and_aggregation(self):
        original = candles(1440)
        raw = original.reset_index()
        raw["time"] = raw.time.map(lambda t: t.value // 1000)
        with patch.object(market_data, "download", return_value=raw):
            d = market_data.load(date(2025, 1, 1), 1, 5)
        self.assertEqual(len(d), 288)
        self.assertAlmostEqual(d.iloc[0].open, original.iloc[0].open)
        self.assertAlmostEqual(d.iloc[0].close, original.iloc[4].close)
        self.assertAlmostEqual(d.iloc[0].volume, original.iloc[:5].volume.sum())

    def test_complete_date_window(self):
        raw = candles(1439).reset_index()
        with patch.object(market_data, "download", return_value=raw):
            with self.assertRaisesRegex(ResearchInputError, "complete requested"):
                market_data.load(date(2025, 1, 1), 1, 5)

    def test_invalid_market_data(self):
        original = candles()
        cases = [
            (original.iloc[:0], "No market candles"),
            (original.drop(original.index[4]), "contiguous"),
            (pd.concat([original.iloc[:1], original]), "Duplicate"),
            (original.assign(high=0.01), "high/low"),
            (original.assign(volume=np.inf), "finite"),
            (original.assign(volume=-1), "nonnegative"),
            (original.set_axis(original.index + pd.Timedelta(seconds=30)), "aligned"),
        ]
        for d, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ResearchInputError, message):
                market_data.validate_candles(d, 1)

    def test_missing_archive_is_actionable(self):
        error = HTTPError("https://example.invalid", 404, "Not found", None, None)
        with patch.object(market_data, "download", side_effect=error):
            with self.assertRaisesRegex(ResearchInputError, "Archive unavailable"):
                market_data.load(date(2025, 1, 1), 1, 5)

    def test_local_csv_drops_only_partial_buckets(self):
        raw = candles(11).iloc[1:].reset_index()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "market.csv"
            raw.to_csv(path, index=False)
            with patch.object(market_data, "DATA_PATH", path):
                d = market_data.load(date(2025, 1, 1), 3, 5, local=True)
            self.assertEqual(len(d), 1)
            self.assertEqual(d.index[0], pd.Timestamp("2025-01-01 00:05", tz="UTC"))


class ModelGuardTests(unittest.TestCase):
    def test_too_few_features_and_valid_single_input(self):
        d = candles()
        for method in ("grouped", "pca", "projection"):
            with self.subTest(method=method):
                with self.assertRaisesRegex(ResearchInputError, "1 financial feature"):
                    evaluate(d, 1, 3, inputs=2, selected_features=["r"], encoding_method=method)
                result = evaluate(d, 1, 3, inputs=1, selected_features=["r"],
                                  encoding_method=method, diagnostics=False)
                self.assertTrue(result["predictions"])
                json.dumps(result, allow_nan=False)

    def test_small_sample(self):
        with self.assertRaisesRegex(ResearchInputError, "Insufficient data"):
            evaluate(candles(48, "60min"), 60, 3)

    def test_quantum_validates_direct_calls(self):
        with self.assertRaisesRegex(ResearchInputError, "at least one component"):
            reservoir(np.ones((20, 1)), n=3, inputs=2)

    def test_uncoupled_equals_control(self):
        result = evaluate(candles(), 1, 3, coupling=0)
        for row in result["predictions"]:
            self.assertEqual(row["quantum"], row["no_interaction"])

    def test_future_perturbation_does_not_change_first_forecast(self):
        original = candles(500)
        horizon = 3
        first = evaluate(original, 1, 3, horizon=horizon, diagnostics=False)["predictions"][0]
        origin_open = pd.Timestamp(first["time"]) - pd.Timedelta(minutes=horizon+1)
        altered = original.copy()
        later = altered.index > origin_open
        altered.loc[later, ["open", "high", "low", "close"]] *= 1.25
        second = evaluate(altered, 1, 3, horizon=horizon, diagnostics=False)["predictions"][0]
        for key in ("quantum", "random_walk", "no_interaction", "linear",
                    "classical_reservoir", "nonlinear"):
            self.assertAlmostEqual(first[key], second[key], places=10, msg=key)
        self.assertNotEqual(first["actual"], second["actual"])


class ApiTests(unittest.TestCase):
    def test_actionable_error_and_cloud_redaction(self):
        password = "test-password-only-not-a-secret"
        token = base64.b64encode(f"researcher:{password}".encode()).decode()
        headers = {"Authorization": f"Basic {token}"}
        with patch.object(main, "CLOUD", True), patch.object(main, "PASSWORD", password), TestClient(main.app) as c:
            self.assertEqual(c.get("/api/health").status_code, 200)
            self.assertEqual(c.get("/research").status_code, 401)
            with patch.object(main, "load", side_effect=ResearchInputError("Insufficient data; increase days")):
                r = c.post("/api/backtest", json={}, headers=headers)
                self.assertEqual(r.status_code, 400)
                self.assertIn("increase days", r.json()["detail"])
            with patch.object(main, "load", side_effect=RuntimeError("internal secret placeholder")):
                with self.assertLogs("backend.main", level="ERROR"):
                    r = c.post("/api/backtest", json={}, headers=headers)
                self.assertEqual(r.status_code, 500)
                self.assertNotIn("internal secret", r.text)

    def test_successful_api_run_and_history(self):
        with TemporaryDirectory() as tmp, patch.object(main, "DATA_DIR", Path(tmp)), \
                patch.object(main, "CLOUD", False), \
                patch.object(main, "load", return_value=candles(400, "5min")), TestClient(main.app) as c:
            response = c.post("/api/backtest", json={"diagnostics": False})
            self.assertEqual(response.status_code, 200, response.text[:250])
            result = response.json()
            self.assertEqual(len(result["metrics"]), 6)
            self.assertTrue(result["predictions"])
            run_id = result["run_id"]
            self.assertEqual(c.get("/api/experiments").json()[0]["run_id"], run_id)
            self.assertEqual(c.get(f"/api/experiments/{run_id}").json(), result)

    def test_saved_experiment_and_corrupt_history(self):
        with TemporaryDirectory() as tmp, patch.object(main, "DATA_DIR", Path(tmp)):
            run_id = uuid4().hex
            valid = dict(run_id=run_id, config={}, metrics=[], source="test")
            main.save_experiment(valid)
            self.assertEqual(json.loads((Path(tmp) / f"{run_id}.json").read_text()), valid)
            (Path(tmp) / "broken.json").write_text("{")
            (Path(tmp) / "array.json").write_text("[]")
            (Path(tmp) / "other.json").write_text('{"run_id": "other"}')
            self.assertFalse(list(Path(tmp).glob("*.tmp")))
            with self.assertLogs("backend.main", level="WARNING"):
                self.assertEqual(main.experiments(), [valid])
            with self.assertRaises(ValueError):
                main.save_experiment({**valid, "metrics": [float("nan")]})
            self.assertEqual(json.loads((Path(tmp) / f"{run_id}.json").read_text()), valid)
