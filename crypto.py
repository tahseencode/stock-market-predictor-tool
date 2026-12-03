"""
Quantitative Crypto Predictor Module
Supports major cryptocurrencies (BTC, ETH, SOL, BNB, XRP, DOGE, ADA, AVAX, etc.)
using Yahoo Finance daily OHLCV data and an Ensemble ML model (RandomForest + GradientBoosting).
"""

from datetime import timedelta
from typing import Dict, Any, Optional, List

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from ai import calculate_technical_indicators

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
}

FEATURE_COLS: List[str] = [
    "ret_1d", "ret_3d", "ret_5d", "ret_10d",
    "sma_10_ratio", "sma_20_ratio", "sma_50_ratio", "sma_200_ratio",
    "rsi_14", "macd_line_ratio", "macd_signal_ratio", "macd_hist_ratio",
    "bb_pct_b", "bb_bandwidth", "atr_ratio", "vol_20",
    "volume_ratio", "intraday_spread",
]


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

    ticker_obj = yf.Ticker(ticker)
    name = ticker
    try:
        info = ticker_obj.info or {}
        name = info.get("shortName") or info.get("longName") or ticker
    except Exception:
        pass

    hist = ticker_obj.history(period="3y", interval="1d")
    if hist.empty or len(hist) < 60:
        hist = yf.download(ticker, period="3y", interval="1d", progress=False)
        if hist.empty or len(hist) < 40:
            return None

    df = calculate_technical_indicators(hist)
    clean_df = df.dropna(subset=FEATURE_COLS + ["target_return"]).copy()
    if len(clean_df) < 30:
        return None

    X = clean_df[FEATURE_COLS]
    y = clean_df["target_return"]

    split_idx = int(len(clean_df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    rf = RandomForestRegressor(
        n_estimators=150,
        max_depth=5,
        min_samples_leaf=4,
        random_state=42,
        n_jobs=-1,
    )
    gbr = GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.03,
        max_depth=3,
        subsample=0.8,
        random_state=42,
    )

    rf.fit(X_train, y_train)
    gbr.fit(X_train, y_train)

    test_pred = 0.5 * rf.predict(X_test) + 0.5 * gbr.predict(X_test)
    direction_acc = float((np.sign(y_test) == np.sign(test_pred)).mean() * 100.0)

    test_actual = clean_df["Close"].iloc[split_idx:].values
    test_prev = test_actual / (1.0 + y_test.values)
    test_pred_px = test_prev * (1.0 + test_pred)
    mape = float(np.mean(np.abs((test_actual - test_pred_px) / test_actual)) * 100.0)

    # Next 1-day expected return from latest observation
    latest_X = df[FEATURE_COLS].iloc[-1:]
    base_daily_ret = float(0.5 * rf.predict(latest_X)[0] + 0.5 * gbr.predict(latest_X)[0])

    # Clip extreme single-day predictions to realistic bounds
    base_daily_ret = float(np.clip(base_daily_ret, -0.12, 0.12))

    last_price = float(df["Close"].iloc[-1])
    latest_rsi = float(df["rsi_14"].iloc[-1])
    latest_atr = float(df["atr_raw"].iloc[-1])
    # Crypto trades 365 days/year
    latest_vol = float(df["ret_1d"].rolling(20).std().iloc[-1] * np.sqrt(365) * 100.0)

    # Multi-day horizon projection with mean-reversion damping & sqrt(h) ATR corridor
    last_date = pd.to_datetime(df.index[-1])
    mean_hist_ret = float(np.clip(y_train.mean(), -0.01, 0.01))
    forecast: List[Dict[str, Any]] = []
    running_price = last_price

    for h in range(1, days + 1):
        decay = 0.85 ** (h - 1)
        step_ret = decay * base_daily_ret + (1.0 - decay) * mean_hist_ret
        running_price = running_price * (1.0 + step_ret)
        margin = 1.96 * latest_atr * np.sqrt(h)
        low_px = max(running_price * 0.05, running_price - margin)
        high_px = running_price + margin
        f_date = (last_date + timedelta(days=h)).strftime("%Y-%m-%d")
        forecast.append({
            "date": f_date,
            "price": round(float(running_price), 6 if running_price < 1 else 2),
            "low": round(float(low_px), 6 if low_px < 1 else 2),
            "high": round(float(high_px), 6 if high_px < 1 else 2),
        })

    final_price = forecast[-1]["price"]
    predicted_change_pct = ((final_price / last_price) - 1.0) * 100.0
    signal = _compute_signal(predicted_change_pct, latest_rsi)

    # Historical slice (last 180 days) with SMA 20 & SMA 50
    hist_df = df.tail(180).copy()
    sma20_series = df["Close"].rolling(20, min_periods=1).mean().tail(180)
    sma50_series = df["Close"].rolling(50, min_periods=1).mean().tail(180)
    precision = 6 if last_price < 1 else 2

    history: List[Dict[str, Any]] = []
    for idx, row in hist_df.iterrows():
        dt_str = idx.strftime("%Y-%m-%d") if hasattr(idx, "strftime") else str(idx)[:10]
        history.append({
            "date": dt_str,
            "close": round(float(row["Close"]), precision),
            "sma20": round(float(sma20_series.loc[idx]), precision),
            "sma50": round(float(sma50_series.loc[idx]), precision),
            "volume": int(row["Volume"]) if not pd.isna(row["Volume"]) else 0,
        })

    return {
        "symbol": ticker,
        "base_symbol": ticker.split("-")[0],
        "name": name,
        "last_price": round(last_price, precision),
        "signal": signal,
        "predicted_change_pct": round(predicted_change_pct, 2),
        "backtest_direction_accuracy_pct": round(direction_acc, 1),
        "backtest_1d_mape_pct": round(mape, 2),
        "rsi": round(latest_rsi, 1),
        "atr": round(latest_atr, precision),
        "annualized_volatility_pct": round(latest_vol, 1),
        "history": history,
        "forecast": forecast,
        "disclaimer": (
            "Cryptocurrency markets are highly volatile and trade 24/7. Forecasts reflect statistical "
            "ensemble patterns on historical daily returns and are not financial advice."
        ),
    }
