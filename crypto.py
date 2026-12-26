"""
Quantitative Crypto Predictor Module
Supports major cryptocurrencies (BTC, ETH, SOL, BNB, XRP, DOGE, ADA, AVAX, etc.)
using Yahoo Finance daily OHLCV data and an Ensemble ML model (RandomForest + GradientBoosting).
"""

import logging
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import timedelta
from typing import Dict, Any, Optional, List

import numpy as np
import pandas as pd
import yfinance as yf

from ai import (
    calculate_technical_indicators,
    train_and_predict_ensemble,
    FEATURE_COLS,
    safe_float,
    PredictionUpstreamError,
)

logger = logging.getLogger(__name__)

CRYPTO_ALIASES: Dict[str, str] = {
    "btc": "BTC-USD",
    "bitcoin": "BTC-USD",
    "eth": "ETH-USD",
    "ethereum": "ETH-USD",
    "sol": "SOL-USD",
    "solana": "SOL-USD",
    "bnb": "BNB-USD",
    "binance": "BNB-USD",
    "binance coin": "BNB-USD",
    "xrp": "XRP-USD",
    "ripple": "XRP-USD",
    "doge": "DOGE-USD",
    "dogecoin": "DOGE-USD",
    "ada": "ADA-USD",
    "cardano": "ADA-USD",
    "avax": "AVAX-USD",
    "avalanche": "AVAX-USD",
    "ltc": "LTC-USD",
    "litecoin": "LTC-USD",
    "dot": "DOT-USD",
    "polkadot": "DOT-USD",
    "matic": "MATIC-USD",
    "polygon": "POL-USD",
    "pol": "POL-USD",
    "link": "LINK-USD",
    "chainlink": "LINK-USD",
    "shib": "SHIB-USD",
    "shiba": "SHIB-USD",
    "shiba inu": "SHIB-USD",
    "uni": "UNI7083-USD",
    "uniswap": "UNI7083-USD",
    "trx": "TRX-USD",
    "tron": "TRX-USD",
    "ton": "TON11419-USD",
    "toncoin": "TON11419-USD",
    "sui": "SUI20947-USD",
    "pepe": "PEPE24478-USD",
    "near": "NEAR-USD",
    "apt": "APT21794-USD",
    "aptos": "APT21794-USD",
    "arb": "ARB11841-USD",
    "arbitrum": "ARB11841-USD",
    "op": "OP-USD",
    "optimism": "OP-USD",
    "atom": "ATOM-USD",
    "cosmos": "ATOM-USD",
    "xlm": "XLM-USD",
    "stellar": "XLM-USD",
    "bch": "BCH-USD",
    "bitcoin cash": "BCH-USD",
    "hbar": "HBAR-USD",
    "hedera": "HBAR-USD",
    "icp": "ICP-USD",
    "internet computer": "ICP-USD",
    "fil": "FIL-USD",
    "filecoin": "FIL-USD",
    "etc": "ETC-USD",
    "ethereum classic": "ETC-USD",
    "vet": "VET-USD",
    "vechain": "VET-USD",
    "algo": "ALGO-USD",
    "algorand": "ALGO-USD",
    "aave": "AAVE-USD",
    "mkr": "MKR-USD",
    "maker": "MKR-USD",
    "ldo": "LDO-USD",
    "lido": "LDO-USD",
    "inj": "INJ-USD",
    "injective": "INJ-USD",
    "sei": "SEI-USD",
    "tia": "TIA22861-USD",
    "celestia": "TIA22861-USD",
    "render": "RENDER-USD",
    "rndr": "RENDER-USD",
    "fet": "FET-USD",
    "fetch": "FET-USD",
    "tao": "TAO22974-USD",
    "bittensor": "TAO22974-USD",
    "kas": "KAS-USD",
    "kaspa": "KAS-USD",
    "stx": "STX4847-USD",
    "stacks": "STX4847-USD",
    "imx": "IMX10603-USD",
    "immutable": "IMX10603-USD",
    "grt": "GRT6719-USD",
    "the graph": "GRT6719-USD",
    "bonk": "BONK-USD",
    "wif": "WIF-USD",
    "dogwifhat": "WIF-USD",
    "floki": "FLOKI-USD",
    "ftm": "FTM-USD",
    "fantom": "FTM-USD",
    "egld": "EGLD-USD",
    "multiversx": "EGLD-USD",
    "xmr": "XMR-USD",
    "monero": "XMR-USD",
    "zec": "ZEC-USD",
    "zcash": "ZEC-USD",
    "eos": "EOS-USD",
    "xtz": "XTZ-USD",
    "tezos": "XTZ-USD",
    "sand": "SAND-USD",
    "sandbox": "SAND-USD",
    "mana": "MANA-USD",
    "decentraland": "MANA-USD",
    "axs": "AXS-USD",
    "axie": "AXS-USD",
    "gala": "GALA-USD",
    "chz": "CHZ-USD",
    "chiliz": "CHZ-USD",
    "crv": "CRV-USD",
    "curve": "CRV-USD",
    "snx": "SNX-USD",
    "synthetix": "SNX-USD",
    "comp": "COMP5692-USD",
    "compound": "COMP5692-USD",
    "cake": "CAKE-USD",
    "pancakeswap": "CAKE-USD",
    "rune": "RUNE-USD",
    "thorchain": "RUNE-USD",
    "kava": "KAVA-USD",
    "flow": "FLOW-USD",
    "iota": "IOTA-USD",
    "qnt": "QNT-USD",
    "quant": "QNT-USD",
    "ena": "ENA-USD",
    "ethena": "ENA-USD",
    "ondo": "ONDO-USD",
    "pyth": "PYTH-USD",
    "jup": "JUP29210-USD",
    "jupiter": "JUP29210-USD",
}


def resolve_crypto_symbol(query: str) -> Optional[str]:
    """Resolves a coin name or ticker (e.g. 'BTC', 'bitcoin', 'ETH-USD') to a Yahoo Finance crypto ticker."""
    if not query or not query.strip():
        return None
    raw = query.strip()
    lower = raw.lower()
    if lower in CRYPTO_ALIASES:
        return CRYPTO_ALIASES[lower]

    upper = raw.upper()
    if upper.endswith("-USD") or upper.endswith("-INR") or upper.endswith("-EUR"):
        return upper
    return f"{upper}-USD"


def _compute_signal(change_pct: float, rsi: float) -> str:
    """Derives a directional trading signal from predicted horizon change and RSI."""
    if change_pct >= 3.0 and rsi < 72:
        return "STRONG BUY"
    if change_pct >= 0.75:
        return "MODERATE BUY"
    if change_pct <= -3.0 and rsi > 28:
        return "STRONG SELL"
    if change_pct <= -0.75:
        return "MODERATE SELL"
    return "HOLD / NEUTRAL"


def predict_crypto(query: str, days: int = 7) -> Optional[Dict[str, Any]]:
    """
    Downloads daily crypto historical data, trains RandomForest + GradientBoosting
    on stationary return features, and generates a multi-day forecast with confidence bounds.
    """
    days = max(1, min(int(days), 30))
    ticker = resolve_crypto_symbol(query)
    if not ticker:
        return None

    try:
        ticker_obj = yf.Ticker(ticker)
        def _fetch_info():
            try:
                return ticker_obj.info or {}
            except Exception:
                return {}

        def _fetch_history():
            h = ticker_obj.history(period="5y", interval="1d")
            if h.empty or len(h) < 60:
                h = yf.download(ticker, period="5y", interval="1d", progress=False)
            return h

        with ThreadPoolExecutor(max_workers=2) as io_pool:
            fut_hist = io_pool.submit(_fetch_history)
            fut_info = io_pool.submit(_fetch_info)
            hist = fut_hist.result()
            try:
                info = fut_info.result(timeout=2.5)
            except (FuturesTimeoutError, Exception):
                info = {}

        name = (info.get("shortName") or info.get("longName") or ticker) if info else ticker
        if hist.empty or len(hist) < 40:
            return None

        df = calculate_technical_indicators(hist)
        target_h_col = f"target_return_{days}d"
        df[target_h_col] = (df["Close"].shift(-days) / df["Close"]) - 1.0

        with ThreadPoolExecutor(max_workers=2) as ml_pool:
            fut_1d = ml_pool.submit(
                train_and_predict_ensemble, df, FEATURE_COLS, "target_return", 1
            )
            fut_hd = ml_pool.submit(
                train_and_predict_ensemble, df, FEATURE_COLS, target_h_col, days
            )
            ens_1d = fut_1d.result()
            ens_hd = fut_hd.result()
        if not ens_1d:
            return None

        direction_acc = ens_1d["directional_hit_rate"]
        always_up_baseline = ens_1d["always_up_baseline"]
        mae_model_pct = ens_1d["mae_model"] * 100.0
        mae_no_change_pct = ens_1d["mae_no_change"] * 100.0
        mape = ens_1d["mape"]
        mape_no_change = ens_1d["mape_no_change"]
        n_test = ens_1d["n_test"]
        beats_direction_baseline = ens_1d["beats_direction_baseline"]
        beats_mae_baseline = ens_1d["beats_mae_baseline"]
        beats_baseline = ens_1d["beats_baseline"]
        resid_q = ens_1d["resid_q"]
        base_daily_ret = float(np.clip(ens_1d["pred_return"], -0.10, 0.10))

        # Direct target-horizon ensemble (gap=max(days, 5)) for empirical multi-day residual quantiles
        # Direct H-Day Horizon Ensemble (already trained concurrently above)
        direct_hd_daily = None
        resid_q_hd = None
        if ens_hd:
            direct_hd_ret = float(np.clip(ens_hd["pred_return"], -0.50, 0.50))
            direct_hd_daily = (1.0 + direct_hd_ret) ** (1.0 / days) - 1.0
            resid_q_hd = ens_hd["resid_q"]

        last_price = safe_float(df["Close"].iloc[-1], 0.0)
        if last_price <= 0:
            return None
        latest_rsi = safe_float(df["rsi_14"].iloc[-1], 50.0)
        latest_atr = safe_float(df["atr_raw"].iloc[-1], last_price * 0.03)
        latest_adx = safe_float(df["adx_14"].iloc[-1], 20.0) if "adx_14" in df else 20.0
        latest_cci = safe_float(df["cci_20"].iloc[-1], 0.0) if "cci_20" in df else 0.0
        latest_williams_r = safe_float(df["williams_r"].iloc[-1], -50.0) if "williams_r" in df else -50.0
        latest_roc_10 = safe_float(df["roc_10"].iloc[-1], 0.0) if "roc_10" in df else 0.0
        obv_now = safe_float(df["obv"].iloc[-1], 0.0) if "obv" in df else 0.0
        obv_sma = safe_float(df["obv_sma20"].iloc[-1], 0.0) if "obv_sma20" in df else 0.0
        obv_trend = "Accumulation" if obv_now >= obv_sma else "Distribution"
        # Crypto trades 365 days/year
        latest_vol = safe_float(df["ret_1d"].rolling(20).std().iloc[-1], 0.04) * np.sqrt(365) * 100.0

        # Multi-day horizon projection using empirical walk-forward residual quantiles (1d -> hd)
        last_date = pd.to_datetime(df.index[-1])
        mean_hist_ret = float(np.clip(ens_1d["mean_train_return"], -0.008, 0.008))
        anchor_ret = direct_hd_daily if direct_hd_daily is not None else mean_hist_ret
        forecast: List[Dict[str, Any]] = []
        running_price = last_price

        for h in range(1, days + 1):
            decay = 0.80 ** (h - 1)
            step_ret = decay * base_daily_ret + (1.0 - decay) * (0.6 * anchor_ret + 0.4 * mean_hist_ret)
            running_price = running_price * (1.0 + step_ret)
            if resid_q_hd is not None and days > 1:
                t = (h - 1) / (days - 1)
                q_lo = (1.0 - t) * resid_q[0] + t * resid_q_hd[0]
                q_hi = (1.0 - t) * resid_q[1] + t * resid_q_hd[1]
            elif resid_q_hd is not None:
                q_lo, q_hi = resid_q_hd[0], resid_q_hd[1]
            else:
                q_lo, q_hi = resid_q[0], resid_q[1]
            low_px = max(running_price * 0.05, running_price * (1.0 + q_lo))
            high_px = max(low_px, running_price * (1.0 + q_hi))
            f_date = (last_date + timedelta(days=h)).strftime("%Y-%m-%d")
            forecast.append({
                "date": f_date,
                "price": round(float(running_price), 6 if running_price < 1 else 2),
                "low": round(float(low_px), 6 if low_px < 1 else 2),
                "high": round(float(high_px), 6 if high_px < 1 else 2),
            })

        final_price = forecast[-1]["price"]
        predicted_change_pct = ((final_price / last_price) - 1.0) * 100.0
        if beats_baseline:
            signal = _compute_signal(predicted_change_pct, latest_rsi)
        else:
            signal = "NEUTRAL (MODEL <= BASELINE)"

        # Historical slice (last 180 days) with SMA 20 & SMA 50
        hist_df = df.tail(180).copy()
        sma20_series = df["Close"].rolling(20, min_periods=1).mean().tail(180)
        sma50_series = df["Close"].rolling(50, min_periods=1).mean().tail(180)
        precision = 6 if last_price < 1 else 2

        history: List[Dict[str, Any]] = []
        for idx, row in hist_df.iterrows():
            dt_str = idx.strftime("%Y-%m-%d") if hasattr(idx, "strftime") else str(idx)[:10]
            s20 = sma20_series.loc[idx]
            s50 = sma50_series.loc[idx]
            history.append({
                "date": dt_str,
                "open": round(safe_float(row["Open"], last_price), precision),
                "high": round(safe_float(row["High"], last_price), precision),
                "low": round(safe_float(row["Low"], last_price), precision),
                "close": round(safe_float(row["Close"], last_price), precision),
                "sma20": round(float(s20), precision) if pd.notna(s20) and np.isfinite(s20) else None,
                "sma50": round(float(s50), precision) if pd.notna(s50) and np.isfinite(s50) else None,
                "volume": int(safe_float(row["Volume"], 0.0)),
            })

        return {
            "symbol": ticker,
            "base_symbol": ticker.split("-")[0],
            "name": name,
            "last_price": round(last_price, precision),
            "signal": signal,
            "predicted_change_pct": round(predicted_change_pct, 2),
            "backtest_direction_accuracy_pct": round(direction_acc, 1),
            "always_up_baseline_pct": round(always_up_baseline, 1),
            "mae_model_pct": round(mae_model_pct, 2),
            "mae_no_change_pct": round(mae_no_change_pct, 2),
            "backtest_1d_mape_pct": round(mape, 2),
            "mape_no_change_pct": round(mape_no_change, 2),
            "n_test": n_test,
            "beats_direction_baseline": beats_direction_baseline,
            "beats_mae_baseline": beats_mae_baseline,
            "beats_baseline": beats_baseline,
            "backtest_series": ens_1d.get("backtest_series", {"dates": [], "actual": [], "predicted": []}),
            "rsi": round(latest_rsi, 1),
            "adx": round(latest_adx, 1),
            "cci": round(latest_cci, 1),
            "williams_r": round(latest_williams_r, 1),
            "roc_10": round(latest_roc_10, 2),
            "obv_trend": obv_trend,
            "atr": round(latest_atr, precision),
            "annualized_volatility_pct": round(latest_vol, 1),
            "history": history,
            "forecast": forecast,
            "disclaimer": (
                "Cryptocurrency markets are highly volatile and trade 24/7. Forecasts reflect statistical "
                "ensemble patterns on historical daily returns and are not financial advice."
            ),
        }
    except PredictionUpstreamError:
        raise
    except Exception as exc:
        logger.exception("Crypto prediction failed for %s", ticker)
        raise PredictionUpstreamError(f"Upstream crypto data or model error for '{ticker}': {exc}") from exc
