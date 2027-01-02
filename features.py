"""
Stationary quantitative technical indicator engineering and feature definitions.
"""

from typing import Dict, Optional

import numpy as np
import pandas as pd

def calculate_technical_indicators(
    df: pd.DataFrame,
    market_ctx: Optional[Dict[str, pd.DataFrame]] = None,
) -> pd.DataFrame:
    """
    Computes professional quantitative indicators.
    All features are stationary or relative to prevent non-stationary drift.
    """
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Guard against corrupted zero/NaN close rows from data feeds
    df = df[df['Close'].notna() & (df['Close'] > 0)].copy()
        
    close = df['Close']
    high = df['High']
    low = df['Low']
    volume = df['Volume']
    
    # 1. Price Momentum / Returns (Stationary)
    df['ret_1d'] = close.pct_change(1)
    df['ret_2d'] = close.pct_change(2)
    df['ret_3d'] = close.pct_change(3)
    df['ret_5d'] = close.pct_change(5)
    df['ret_10d'] = close.pct_change(10)
    df['ret_20d'] = close.pct_change(20)
    
    # 2. Moving Average Distance Ratios (Stationary)
    sma_10 = close.rolling(10, min_periods=5).mean()
    sma_20 = close.rolling(20, min_periods=10).mean()
    sma_50 = close.rolling(50, min_periods=15).mean()
    sma_200 = close.rolling(200, min_periods=20).mean()
    
    df['sma_10_ratio'] = (close / sma_10) - 1.0
    df['sma_20_ratio'] = (close / sma_20) - 1.0
    df['sma_50_ratio'] = (close / sma_50) - 1.0
    df['sma_200_ratio'] = (close / sma_200) - 1.0
    
    # 3. Relative Strength Index (RSI - 14 & Fast RSI - 7)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    df['rsi_14'] = 100.0 - (100.0 / (1.0 + rs))

    gain_7 = delta.clip(lower=0).rolling(7).mean()
    loss_7 = (-delta.clip(upper=0)).rolling(7).mean()
    rs_7 = gain_7 / (loss_7 + 1e-9)
    df['rsi_7'] = 100.0 - (100.0 / (1.0 + rs_7))
    
    # 4. Moving Average Convergence Divergence (MACD) & EMA Ratios
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    df['ema_12_ratio'] = (close / ema_12) - 1.0
    df['ema_26_ratio'] = (close / ema_26) - 1.0
    macd_line = ema_12 - ema_26
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()
    df['macd_line_ratio'] = macd_line / close
    df['macd_signal_ratio'] = macd_signal / close
    df['macd_hist_ratio'] = (macd_line - macd_signal) / close
    
    # 5. Bollinger Bands (20-day, 2 std)
    std_20 = close.rolling(20).std()
    bb_upper = sma_20 + (2.0 * std_20)
    bb_lower = sma_20 - (2.0 * std_20)
    df['bb_pct_b'] = (close - bb_lower) / ((bb_upper - bb_lower) + 1e-9)
    df['bb_bandwidth'] = (bb_upper - bb_lower) / (sma_20 + 1e-9)
    
    # 6. Average True Range (ATR - 14) normalized by price
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    df['atr_raw'] = atr
    df['atr_ratio'] = atr / close
    
    # 7. Volatility & Volatility Regime
    df['vol_20'] = df['ret_1d'].rolling(20).std() * np.sqrt(252)
    vol_5 = df['ret_1d'].rolling(5).std() * np.sqrt(252)
    df['vol_regime'] = vol_5 / (df['vol_20'] + 1e-9)
    
    # 8. Volume Dynamics
    vol_sma20 = volume.rolling(20).mean()
    df['volume_ratio'] = volume / (vol_sma20 + 1e-9)
    
    # 9. Daily Intraday Spread, Closing Position & Overnight Gap
    df['intraday_spread'] = (high - low) / close
    df['close_pos_in_range'] = (close - low) / ((high - low) + 1e-9)
    if 'Open' in df.columns:
        open_px = df['Open'].squeeze() if isinstance(df['Open'], pd.DataFrame) else df['Open']
        df['gap_pct'] = (open_px - close.shift(1)) / (close.shift(1) + 1e-9)
    else:
        df['gap_pct'] = 0.0
    
    # 10. Stochastic Oscillator (%K, %D - 14-period)
    low_14 = low.rolling(14, min_periods=5).min()
    high_14 = high.rolling(14, min_periods=5).max()
    stoch_k = 100.0 * (close - low_14) / ((high_14 - low_14) + 1e-9)
    df['stoch_k'] = stoch_k
    df['stoch_d'] = stoch_k.rolling(3, min_periods=1).mean()

    # 11. Williams %R (14-period)
    df['williams_r'] = -100.0 * (high_14 - close) / ((high_14 - low_14) + 1e-9)

    # 12. Commodity Channel Index (CCI - 20-period)
    tp = (high + low + close) / 3.0
    tp_sma20 = tp.rolling(20, min_periods=5).mean()
    tp_mad20 = (tp - tp_sma20).abs().rolling(20, min_periods=5).mean()
    df['cci_20'] = (tp - tp_sma20) / (0.015 * tp_mad20 + 1e-9)

    # 13. Average Directional Index (ADX - 14-period)
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr_14 = atr.replace(0.0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).rolling(14, min_periods=5).mean() / (atr_14 + 1e-9)
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).rolling(14, min_periods=5).mean() / (atr_14 + 1e-9)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-9)
    df['adx_14'] = dx.rolling(14, min_periods=5).mean()

    # 14. Rate of Change (ROC - 10-day %) & On-Balance Volume (OBV)
    df['roc_10'] = df['ret_10d'] * 100.0
    obv_dir = np.sign(close.diff().fillna(0.0))
    df['obv'] = (obv_dir * volume.fillna(0.0)).cumsum()
    df['obv_sma20'] = df['obv'].rolling(20, min_periods=5).mean()

    # 15. Market Context Features (Benchmark NIFTY50/S&P500, VIX, Sector Index)
    # Strictly backward-looking ffill alignment (zero future leakage)
    base_idx = pd.to_datetime(df.index).normalize()
    bench_df = (market_ctx or {}).get("benchmark")
    vix_df = (market_ctx or {}).get("vix")
    sec_df = (market_ctx or {}).get("sector")

    if bench_df is not None and not bench_df.empty and "Close" in bench_df:
        b_s = bench_df["Close"].copy()
        b_s.index = pd.to_datetime(b_s.index).normalize()
        b_s = b_s[~b_s.index.duplicated(keep="last")].reindex(base_idx, method="ffill")
        b_vals = pd.Series(b_s.values, index=df.index)
        df["mkt_ret_1d"] = b_vals.pct_change(1).fillna(0.0)
        df["mkt_ret_5d"] = b_vals.pct_change(5).fillna(0.0)
        df["rel_strength_5d"] = (df["ret_5d"] - df["mkt_ret_5d"]).fillna(0.0)
    else:
        df["mkt_ret_1d"] = 0.0
        df["mkt_ret_5d"] = 0.0
        df["rel_strength_5d"] = 0.0

    if vix_df is not None and not vix_df.empty and "Close" in vix_df:
        v_s = vix_df["Close"].copy()
        v_s.index = pd.to_datetime(v_s.index).normalize()
        v_s = v_s[~v_s.index.duplicated(keep="last")].reindex(base_idx, method="ffill")
        v_vals = pd.Series(v_s.values, index=df.index)
        df["vix_level"] = (v_vals / 100.0).fillna(0.18)
        df["vix_chg_5d"] = v_vals.pct_change(5).fillna(0.0)
    else:
        df["vix_level"] = 0.18
        df["vix_chg_5d"] = 0.0

    if sec_df is not None and not sec_df.empty and "Close" in sec_df:
        s_s = sec_df["Close"].copy()
        s_s.index = pd.to_datetime(s_s.index).normalize()
        s_s = s_s[~s_s.index.duplicated(keep="last")].reindex(base_idx, method="ffill")
        s_vals = pd.Series(s_s.values, index=df.index)
        df["sector_ret_5d"] = s_vals.pct_change(5).fillna(0.0)
    else:
        df["sector_ret_5d"] = 0.0

    # Targets: Next Day Return & 5-Day Forward Return
    df['target_return'] = df['ret_1d'].shift(-1)
    df['target_return_5d'] = (close.shift(-5) / close) - 1.0
    
    return df


FEATURE_COLS = [
    'ret_1d', 'ret_2d', 'ret_3d', 'ret_5d', 'ret_10d', 'ret_20d',
    'sma_10_ratio', 'sma_20_ratio', 'sma_50_ratio', 'sma_200_ratio',
    'ema_12_ratio', 'ema_26_ratio',
    'rsi_14', 'rsi_7', 'macd_line_ratio', 'macd_signal_ratio', 'macd_hist_ratio',
    'bb_pct_b', 'bb_bandwidth', 'atr_ratio', 'vol_20', 'vol_regime',
    'volume_ratio', 'intraday_spread', 'close_pos_in_range', 'gap_pct',
    'stoch_k', 'stoch_d',
    'mkt_ret_1d', 'mkt_ret_5d', 'rel_strength_5d', 'vix_level', 'vix_chg_5d', 'sector_ret_5d',
]

FEATURE_LABELS = {
    'ret_1d': '1-Day Return',
    'ret_2d': '2-Day Return',
    'ret_3d': '3-Day Return',
    'ret_5d': '5-Day Momentum',
    'ret_10d': '10-Day Momentum',
    'ret_20d': '20-Day Trend',
    'sma_10_ratio': 'Price vs SMA 10',
    'sma_20_ratio': 'Price vs SMA 20',
    'sma_50_ratio': 'Price vs SMA 50',
    'sma_200_ratio': 'Price vs SMA 200',
    'ema_12_ratio': 'Price vs EMA 12',
    'ema_26_ratio': 'Price vs EMA 26',
    'rsi_14': 'RSI (14-Day)',
    'rsi_7': 'Fast RSI (7-Day)',
    'macd_line_ratio': 'MACD Line',
    'macd_signal_ratio': 'MACD Signal',
    'macd_hist_ratio': 'MACD Histogram',
    'bb_pct_b': 'Bollinger %B',
    'bb_bandwidth': 'Bollinger Width',
    'atr_ratio': 'ATR Volatility %',
    'vol_20': '20-Day Volatility',
    'vol_regime': 'Volatility Regime',
    'volume_ratio': 'Volume Ratio',
    'intraday_spread': 'Intraday Range',
    'close_pos_in_range': 'Close in Range',
    'gap_pct': 'Overnight Gap %',
    'stoch_k': 'Stochastic %K',
    'stoch_d': 'Stochastic %D',
    'mkt_ret_1d': 'Market Index 1D Return',
    'mkt_ret_5d': 'Market Index 5D Return',
    'rel_strength_5d': 'Rel. Strength vs Index',
    'vix_level': 'VIX Level',
    'vix_chg_5d': 'VIX 5-Day Change',
    'sector_ret_5d': 'Sector Index 5D Return',
}


