"""
Unit and API tests for ticker resolution, indicator calculations,
invalid symbol handling, and /api/chat rate-limit / env-var protection.
"""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app as app_module
from chat import init_gemini
from data import get_currency_symbol, resolve_ticker
from features import FEATURE_COLS, calculate_technical_indicators
from model import train_and_predict_ensemble


def _make_ohlcv(n: int = 260) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2025-01-01", periods=n, freq="B")
    close = 100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.015, size=n))
    open_px = close * (1.0 + rng.normal(0.0, 0.004, size=n))
    high = np.maximum(open_px, close) * (1.0 + np.abs(rng.normal(0.005, 0.003, size=n)))
    low = np.minimum(open_px, close) * (1.0 - np.abs(rng.normal(0.005, 0.003, size=n)))
    volume = rng.integers(100_000, 2_000_000, size=n)
    return pd.DataFrame(
        {"Open": open_px, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )


class PredictorTests(unittest.TestCase):
    def test_ticker_resolution_and_currency(self):
        self.assertEqual(resolve_ticker("Reliance"), "RELIANCE.NS")
        self.assertEqual(resolve_ticker("reliance", preferred_market="in"), "RELIANCE.NS")
        self.assertEqual(resolve_ticker("Apple"), "AAPL")
        self.assertIsNone(resolve_ticker(""))
        self.assertIsNone(resolve_ticker("   "))
        self.assertEqual(get_currency_symbol("INR", "RELIANCE.NS"), "₹")
        self.assertEqual(get_currency_symbol("USD", "AAPL"), "$")

    def test_indicator_calculations(self):
        raw = _make_ohlcv(260)
        df = calculate_technical_indicators(raw)

        for col in FEATURE_COLS:
            self.assertIn(col, df.columns, f"Missing feature column: {col}")

        self.assertIn("target_return", df.columns)
        self.assertIn("target_return_5d", df.columns)
        self.assertTrue(pd.isna(df["target_return"].iloc[-1]))
        self.assertTrue(df["target_return_5d"].iloc[-5:].isna().all())

        tail_valid = df[FEATURE_COLS].iloc[-30:]
        self.assertFalse(tail_valid.isna().any().any())
        self.assertTrue(np.isfinite(tail_valid.values).all())
        self.assertTrue(((df["rsi_14"].dropna() >= 0.0) & (df["rsi_14"].dropna() <= 100.0)).all())
        self.assertTrue((df["atr_raw"].dropna() > 0.0).all())
        self.assertTrue((df["bb_bandwidth"].dropna() >= 0.0).all())

    def test_market_context_linear_baseline_and_feature_importance(self):
        raw = _make_ohlcv(260)
        bench = _make_ohlcv(260)
        vix = _make_ohlcv(260)
        vix["Close"] = 18.0
        sec = _make_ohlcv(260)
        df = calculate_technical_indicators(
            raw,
            market_ctx={"benchmark": bench, "vix": vix, "sector": sec},
        )
        for col in ("mkt_ret_1d", "mkt_ret_5d", "rel_strength_5d", "vix_level", "vix_chg_5d", "sector_ret_5d"):
            self.assertIn(col, df.columns)
            self.assertTrue(np.isfinite(df[col].iloc[-1]))

        ens = train_and_predict_ensemble(df, FEATURE_COLS, target_col="target_return", horizon=1)
        self.assertIsNotNone(ens)
        self.assertIn("mae_linear", ens)
        self.assertIn("hit_rate_linear", ens)
        self.assertIn("beats_linear", ens)
        fi = ens.get("feature_importance", [])
        self.assertGreater(len(fi), 0)
        self.assertTrue(all("label" in x and "importance_pct" in x for x in fi))

    def test_api_invalid_symbols(self):
        client = TestClient(app_module.app)

        r_empty = client.get("/api/predict?query=%20%20")
        self.assertEqual(r_empty.status_code, 400)

        with patch("app.resolve_ticker", return_value=None):
            r_unknown = client.get("/api/predict?query=UNKNOWN_TICKER_XYZ")
            self.assertEqual(r_unknown.status_code, 400)

        r_bad_crypto = client.get("/api/crypto/NOT_A_REAL_COIN_999")
        self.assertIn(r_bad_crypto.status_code, (400, 404))

        r_bad_ohlc = client.get("/api/ohlc?ticker=BAD$$SYMBOL&interval=1m")
        self.assertEqual(r_bad_ohlc.status_code, 400)

        r_bad_iv = client.get("/api/ohlc?ticker=AAPL&interval=99z")
        self.assertEqual(r_bad_iv.status_code, 400)

        r_bad_tick = client.get("/api/tick?ticker=BAD$$SYMBOL")
        self.assertEqual(r_bad_tick.status_code, 400)

    def test_chat_rate_limit_and_gemini_env_var(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GEMINI_API_KEY", None)
            ctype, cobj = init_gemini()
            self.assertEqual((ctype, cobj), (None, None))

        client = TestClient(app_module.app)
        app_module._chat_ip_hits.clear()

        for _ in range(app_module.CHAT_RATE_LIMIT):
            res = client.post("/api/chat", json={"message": "hello"})
            self.assertEqual(res.status_code, 200)

        blocked = client.post("/api/chat", json={"message": "hello again"})
        self.assertEqual(blocked.status_code, 429)
        app_module._chat_ip_hits.clear()


if __name__ == "__main__":
    unittest.main()
