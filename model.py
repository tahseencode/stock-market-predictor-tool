"""
Walk-forward TimeSeriesSplit ensemble training, prediction, and report formatting.
"""

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data import PredictionUpstreamError, fetch_market_context, fetch_yahoo_ohlc_fast, get_currency_symbol, safe_float
from features import FEATURE_COLS, FEATURE_LABELS, calculate_technical_indicators

logger = logging.getLogger(__name__)

def _build_ensemble_models(fast: bool = False):
    """Creates a diverse 4-model ensemble combining tree ensembles, histogram boosting, and Ridge regression."""
    is_vercel = bool(os.environ.get("VERCEL"))
    tree_jobs = 1 if is_vercel else -1
    if fast:
        n_trees = 24
        n_gbr = 25
    elif is_vercel:
        n_trees = 40
        n_gbr = 40
    else:
        n_trees = 60
        n_gbr = 55
    return {
        "rf": RandomForestRegressor(
            n_estimators=n_trees,
            max_depth=5,
            min_samples_leaf=5,
            max_features=0.7,
            random_state=42,
            n_jobs=tree_jobs,
        ),
        "et": ExtraTreesRegressor(
            n_estimators=n_trees,
            max_depth=6,
            min_samples_leaf=5,
            max_features=0.7,
            random_state=42,
            n_jobs=tree_jobs,
        ),
        "gbr": HistGradientBoostingRegressor(
            max_iter=n_gbr,
            learning_rate=0.05 if (fast or is_vercel) else 0.04,
            max_depth=3,
            l2_regularization=1.0,
            random_state=42,
        ),
        "ridge": Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=50.0)),
        ]),
    }


def _fit_with_weights(model, X_df, y_series, sample_weight):
    """Fits a sklearn model or Pipeline with sample_weight."""
    if isinstance(model, Pipeline):
        model.fit(X_df, y_series, ridge__sample_weight=sample_weight)
    else:
        model.fit(X_df, y_series, sample_weight=sample_weight)


def train_and_predict_ensemble(
    df: pd.DataFrame,
    feature_cols: list,
    target_col: str = "target_return",
    horizon: int = 1,
) -> Optional[Dict[str, Any]]:
    """
    Walk-forward TimeSeriesSplit evaluation + 4-model recency-weighted ensemble:
    1. 5-fold TimeSeriesSplit with gap=max(horizon, 5) to prevent multi-day label leakage
    2. Compares model against Always-Up directional baseline and No-Change MAE baseline
    3. Computes empirical 95% residual quantiles (2.5% / 97.5%) from OOS predictions
    4. Refits on 100% of labeled data so live forecasts reflect the newest market regime
    """
    clean_df = df.dropna(subset=feature_cols + [target_col]).copy()
    if len(clean_df) < 50:
        return None

    X = clean_df[feature_cols].replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    y = clean_df[target_col]

    is_vercel = bool(os.environ.get("VERCEL"))
    gap = max(int(horizon), 5)
    n_total = len(clean_df)
    target_splits = 3 if is_vercel else 4
    target_test = 45 if is_vercel else 50
    if n_total >= 320:
        n_splits, test_size = target_splits, target_test
    else:
        test_size = max(12, min(target_test, (n_total - 35) // 6))
        n_splits = min(target_splits, max(2, (n_total - 25) // (test_size + gap)))

    tscv = TimeSeriesSplit(n_splits=n_splits, gap=gap, test_size=test_size)
    oos = pd.Series(np.nan, index=y.index, dtype=float)
    linear_oos = pd.Series(np.nan, index=y.index, dtype=float)
    learned_weights = None

    for tr, te in tscv.split(X):
        X_tr, y_tr = X.iloc[tr], y.iloc[tr]
        X_te = X.iloc[te]

        # Learn per-model inverse-MAE weights once on the first chronological validation slice
        if learned_weights is None:
            weights_map = {"rf": 0.25, "et": 0.25, "gbr": 0.30, "ridge": 0.20}
            val_split = max(20, int(len(X_tr) * 0.8))
            if val_split - gap >= 20 and len(X_tr) - val_split >= 12:
                X_sub, X_val = X_tr.iloc[:val_split - gap], X_tr.iloc[val_split:]
                y_sub, y_val = y_tr.iloc[:val_split - gap], y_tr.iloc[val_split:]
                lo_s, hi_s = np.quantile(y_sub, [0.01, 0.99])
                y_sub_w = y_sub.clip(lo_s, hi_s)
                sw_sub = np.exp(np.linspace(-1.5, 0.0, len(X_sub)))

                val_models = _build_ensemble_models(fast=True)
                inv_maes = {}
                for name, mdl in val_models.items():
                    _fit_with_weights(mdl, X_sub, y_sub_w, sw_sub)
                    mae_v = float(np.mean(np.abs(y_val.values - mdl.predict(X_val))))
                    inv_maes[name] = 1.0 / (mae_v + 1e-6)
                total_inv = sum(inv_maes.values())
                weights_map = {k: v / total_inv for k, v in inv_maes.items()}
            learned_weights = weights_map

        lo_tr, hi_tr = np.quantile(y_tr, [0.01, 0.99])
        y_tr_w = y_tr.clip(lo_tr, hi_tr)
        sw_tr = np.exp(np.linspace(-1.5, 0.0, len(X_tr)))

        fold_models = _build_ensemble_models(fast=True)
        fold_pred = np.zeros(len(X_te))
        for name, mdl in fold_models.items():
            _fit_with_weights(mdl, X_tr, y_tr_w, sw_tr)
            fold_pred += learned_weights[name] * mdl.predict(X_te)
        oos.iloc[te] = fold_pred

        lin_pipe = Pipeline([("scaler", StandardScaler()), ("lr", LinearRegression())])
        lin_pipe.fit(X_tr, y_tr_w, lr__sample_weight=sw_tr)
        linear_oos.iloc[te] = lin_pipe.predict(X_te)

    last_weights = learned_weights or {"rf": 0.25, "et": 0.25, "gbr": 0.30, "ridge": 0.20}

    m = oos.notna()
    n_test = int(m.sum())
    if n_test == 0:
        return None

    y_oos = y[m]
    p_oos = oos[m]
    lin_p = linear_oos[m]
    resid = y_oos - p_oos

    hit_rate = float((np.sign(p_oos) == np.sign(y_oos)).mean() * 100.0)
    always_up_baseline = float((y_oos > 0).mean() * 100.0)
    mae_model = float(resid.abs().mean())
    mae_no_change = float(y_oos.abs().mean())
    mae_linear = float((y_oos - lin_p).abs().mean())
    hit_rate_linear = float((np.sign(lin_p) == np.sign(y_oos)).mean() * 100.0)
    resid_q = np.quantile(resid, [0.025, 0.975])

    # Price-level MAPE for both model and no-change ("tomorrow = today") baseline
    oos_actual_prices = clean_df["Close"].loc[m].values
    denom = np.where(np.abs(1.0 + y_oos.values) > 1e-9, 1.0 + y_oos.values, 1.0)
    oos_prev_prices = oos_actual_prices / denom
    oos_pred_prices = oos_prev_prices * (1.0 + p_oos.values)
    valid_px = oos_actual_prices > 0
    if np.any(valid_px):
        mape = float(np.mean(np.abs((oos_actual_prices[valid_px] - oos_pred_prices[valid_px]) / oos_actual_prices[valid_px])) * 100.0)
        mape_no_change = float(np.mean(np.abs((oos_actual_prices[valid_px] - oos_prev_prices[valid_px]) / oos_actual_prices[valid_px])) * 100.0)
    else:
        mape, mape_no_change = 0.0, 0.0

    beats_direction_baseline = hit_rate > always_up_baseline
    beats_mae_baseline = mae_model < mae_no_change
    beats_baseline = bool(beats_direction_baseline and beats_mae_baseline)
    beats_linear = bool(mae_model <= mae_linear and hit_rate >= hit_rate_linear)

    # Refit on 100% of labeled data so live prediction reflects the latest market regime
    lo_all, hi_all = np.quantile(y, [0.01, 0.99])
    y_all_w = y.clip(lo_all, hi_all)
    sw_all = np.exp(np.linspace(-1.5, 0.0, len(X)))

    live_models = _build_ensemble_models()
    latest_features_df = (
        df[feature_cols]
        .replace([np.inf, -np.inf], np.nan)
        .ffill()
        .fillna(0.0)
        .iloc[-1:]
    )
    pred_return = 0.0
    for name, mdl in live_models.items():
        _fit_with_weights(mdl, X, y_all_w, sw_all)
        pred_return += last_weights[name] * safe_float(mdl.predict(latest_features_df)[0], 0.0)

    # Compute blended feature importance across RF, ExtraTrees, and standardized Ridge
    imp_vec = np.zeros(len(feature_cols), dtype=float)
    w_sum = 0.0
    for name in ("rf", "et"):
        fi = getattr(live_models[name], "feature_importances_", None)
        if fi is not None and len(fi) == len(feature_cols):
            fi_norm = fi / (np.sum(fi) + 1e-12)
            imp_vec += last_weights.get(name, 0.25) * fi_norm
            w_sum += last_weights.get(name, 0.25)
    ridge_mdl = live_models["ridge"].named_steps.get("ridge")
    if ridge_mdl is not None and hasattr(ridge_mdl, "coef_"):
        rc = np.abs(np.asarray(ridge_mdl.coef_, dtype=float))
        rc_norm = rc / (np.sum(rc) + 1e-12)
        imp_vec += last_weights.get("ridge", 0.20) * rc_norm
        w_sum += last_weights.get("ridge", 0.20)
    if w_sum > 0:
        imp_vec = imp_vec / w_sum
    imp_total = float(np.sum(imp_vec)) or 1.0
    top_idx = np.argsort(imp_vec)[::-1][:8]
    feature_importance = [
        {
            "feature": feature_cols[i],
            "label": FEATURE_LABELS.get(feature_cols[i], feature_cols[i]),
            "importance_pct": round(float(imp_vec[i] / imp_total) * 100.0, 1),
            "value": round(safe_float(latest_features_df.iloc[0, i], 0.0), 4),
        }
        for i in top_idx
    ]

    oos_dates = [d.strftime("%Y-%m-%d") if hasattr(d, "strftime") else str(d)[:10] for d in y_oos.index]
    backtest_series = {
        "dates": oos_dates[-120:],
        "actual": [round(safe_float(v, 0.0), 4) for v in oos_actual_prices[-120:]],
        "predicted": [round(safe_float(v, 0.0), 4) for v in oos_pred_prices[-120:]],
    }

    return {
        "pred_return": safe_float(pred_return, 0.0),
        "directional_hit_rate": safe_float(hit_rate, 50.0),
        "always_up_baseline": safe_float(always_up_baseline, 50.0),
        "mae_model": safe_float(mae_model, 0.0),
        "mae_no_change": safe_float(mae_no_change, 0.0),
        "mae_linear": safe_float(mae_linear, 0.0),
        "hit_rate_linear": safe_float(hit_rate_linear, 50.0),
        "beats_linear": beats_linear,
        "mape": safe_float(mape, 0.0),
        "mape_no_change": safe_float(mape_no_change, 0.0),
        "resid_q": [safe_float(resid_q[0], -0.02), safe_float(resid_q[1], 0.02)],
        "n_test": n_test,
        "beats_direction_baseline": beats_direction_baseline,
        "beats_mae_baseline": beats_mae_baseline,
        "beats_baseline": beats_baseline,
        "feature_importance": feature_importance,
        "backtest_series": backtest_series,
        "mean_train_return": safe_float(y.mean(), 0.0),
        "weights": last_weights,
    }

def predict_stock(ticker: str) -> Optional[Dict[str, Any]]:
    """
    Downloads historical data, trains a 4-model ensemble,
    and computes expected price, directional hit rate, confidence intervals, and key levels.
    """
    try:
        hist, meta = fetch_yahoo_ohlc_fast(ticker, range_str="3y", interval="1d")
        if hist.empty or len(hist) < 40:
            return None

        default_curr = "INR" if (".NS" in ticker or ".BO" in ticker or ticker.startswith("^NSE") or ticker.startswith("^BSE")) else "USD"
        currency_code = meta.get("currency") or default_curr
        currency_sym = get_currency_symbol(currency_code, ticker)

        company_name = meta.get("longName") or meta.get("shortName") or ticker
        sector = "General Market"
        industry = "Equity"
        market_cap = None
        pe_ratio = None
        week_52_high = meta.get("fiftyTwoWeekHigh")
        week_52_low = meta.get("fiftyTwoWeekLow")
        beta = None
        dividend_yield = None
        avg_volume = meta.get("regularMarketVolume")
                
        market_ctx = fetch_market_context(ticker, sector=sector)
        df = calculate_technical_indicators(hist, market_ctx=market_ctx)

        # Train 1-Day and 5-Day Walk-Forward Ensembles concurrently
        with ThreadPoolExecutor(max_workers=2) as ml_pool:
            fut_1d = ml_pool.submit(
                train_and_predict_ensemble, df, FEATURE_COLS, "target_return", 1
            )
            fut_5d = ml_pool.submit(
                train_and_predict_ensemble, df, FEATURE_COLS, "target_return_5d", 5
            )
            ens_1d = fut_1d.result()
            ens_5d = fut_5d.result()
        if not ens_1d:
            return None

        pred_return = float(np.clip(ens_1d["pred_return"], -0.10, 0.10))
        directional_hit_rate = ens_1d["directional_hit_rate"]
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

        current_close = float(df['Close'].iloc[-1])
        predicted_close = current_close * (1.0 + pred_return)

        # Technical metrics
        latest_rsi = safe_float(df['rsi_14'].iloc[-1], 50.0)
        latest_atr = safe_float(df['atr_raw'].iloc[-1], current_close * 0.015)
        latest_vol = safe_float(df['vol_20'].iloc[-1], 0.25) * 100.0
        latest_macd_hist = safe_float(df['macd_hist_ratio'].iloc[-1], 0.0)

        # Empirical 95% Confidence Corridor from walk-forward out-of-sample residual quantiles
        range_lower = max(0.01, current_close * (1.0 + pred_return + resid_q[0]))
        range_upper = max(range_lower, current_close * (1.0 + pred_return + resid_q[1]))

        # Direct 5-Day Swing Horizon Ensemble (already trained concurrently above)
        if ens_5d:
            pred_5d_return = float(np.clip(ens_5d["pred_return"], -0.25, 0.25))
            resid_q_5d = ens_5d["resid_q"]
            range_5d_lower = max(0.01, current_close * (1.0 + pred_5d_return + resid_q_5d[0]))
            range_5d_upper = max(range_5d_lower, current_close * (1.0 + pred_5d_return + resid_q_5d[1]))
        else:
            pred_5d_return = float(np.clip(pred_return * 2.2, -0.20, 0.20))
            hist_5d = df["target_return_5d"].dropna() if "target_return_5d" in df else pd.Series(dtype=float)
            q5 = np.quantile(hist_5d, [0.025, 0.975]) if len(hist_5d) >= 20 else resid_q
            range_5d_lower = max(0.01, current_close * (1.0 + pred_5d_return + float(q5[0])))
            range_5d_upper = max(range_5d_lower, current_close * (1.0 + pred_5d_return + float(q5[1])))
        predicted_5d_price = current_close * (1.0 + pred_5d_return)
        
        # Support and Resistance Ladder
        recent_20 = df['Close'].iloc[-20:]
        recent_high = float(df['High'].iloc[-20:].max())
        recent_low = float(df['Low'].iloc[-20:].min())
        pivot = (recent_high + recent_low + current_close) / 3.0
        r1 = (2.0 * pivot) - recent_low
        s1 = (2.0 * pivot) - recent_high
        r2 = pivot + (recent_high - recent_low)
        s2 = pivot - (recent_high - recent_low)
        
        # 52-Week High & Low fallback
        if week_52_high is None and len(df) >= 20:
            week_52_high = float(df['High'].iloc[-252:].max()) if len(df) >= 252 else float(df['High'].max())
        if week_52_low is None and len(df) >= 20:
            week_52_low = float(df['Low'].iloc[-252:].min()) if len(df) >= 252 else float(df['Low'].min())
            
        # Stochastic Oscillator & Extended Technicals
        latest_stoch_k = safe_float(df['stoch_k'].iloc[-1], 50.0) if 'stoch_k' in df else 50.0
        latest_stoch_d = safe_float(df['stoch_d'].iloc[-1], 50.0) if 'stoch_d' in df else 50.0
        latest_adx = safe_float(df['adx_14'].iloc[-1], 20.0) if 'adx_14' in df else 20.0
        latest_cci = safe_float(df['cci_20'].iloc[-1], 0.0) if 'cci_20' in df else 0.0
        latest_williams_r = safe_float(df['williams_r'].iloc[-1], -50.0) if 'williams_r' in df else -50.0
        latest_roc_10 = safe_float(df['roc_10'].iloc[-1], 0.0) if 'roc_10' in df else 0.0
        obv_now = safe_float(df['obv'].iloc[-1], 0.0) if 'obv' in df else 0.0
        obv_sma = safe_float(df['obv_sma20'].iloc[-1], 0.0) if 'obv_sma20' in df else 0.0
        obv_trend = "Accumulation" if obv_now >= obv_sma else "Distribution"

        # Technical Consensus Breakdown
        bullish_count = 0
        bearish_count = 0
        neutral_count = 0

        sma10_val = float(df['Close'].rolling(10, min_periods=5).mean().iloc[-1])
        sma20_val = float(df['Close'].rolling(20, min_periods=10).mean().iloc[-1])
        sma50_val = float(df['Close'].rolling(50, min_periods=15).mean().iloc[-1])
        sma200_val = float(df['Close'].rolling(200, min_periods=20).mean().iloc[-1])

        if current_close > sma10_val: bullish_count += 1
        else: bearish_count += 1

        if current_close > sma20_val: bullish_count += 1
        else: bearish_count += 1

        if current_close > sma50_val: bullish_count += 1
        else: bearish_count += 1

        if current_close > sma200_val: bullish_count += 1
        else: bearish_count += 1

        if latest_rsi > 70: bearish_count += 1
        elif latest_rsi < 30: bullish_count += 1
        else: neutral_count += 1

        if latest_macd_hist > 0: bullish_count += 1
        else: bearish_count += 1

        if latest_stoch_k > latest_stoch_d and latest_stoch_k < 80: bullish_count += 1
        elif latest_stoch_k < latest_stoch_d and latest_stoch_k > 20: bearish_count += 1
        else: neutral_count += 1

        if latest_cci > 100: bullish_count += 1
        elif latest_cci < -100: bearish_count += 1
        else: neutral_count += 1

        if latest_williams_r < -80: bullish_count += 1
        elif latest_williams_r > -20: bearish_count += 1
        else: neutral_count += 1

        # Only let the ML prediction vote (+2 / -2) if it beats both directional and MAE baselines
        if beats_baseline:
            if pred_return > 0.001: bullish_count += 2
            elif pred_return < -0.001: bearish_count += 2
            else: neutral_count += 1
        else:
            neutral_count += 1

        # Chart Data for Frontend (full history up to 252 trading days)
        chart_slice = df.iloc[-252:].copy() if len(df) >= 252 else df.copy()
        px_prec = 4 if current_close < 1 else 2
        dates_list = [d.strftime('%Y-%m-%d') if hasattr(d, 'strftime') else str(d)[:10] for d in chart_slice.index]
        open_list = [round(safe_float(p, current_close), px_prec) for p in chart_slice['Open']]
        high_list = [round(safe_float(p, current_close), px_prec) for p in chart_slice['High']]
        low_list = [round(safe_float(p, current_close), px_prec) for p in chart_slice['Low']]
        close_list = [round(safe_float(p, current_close), px_prec) for p in chart_slice['Close']]
        sma20_series = df['Close'].rolling(20, min_periods=5).mean().reindex(chart_slice.index)
        sma50_series = df['Close'].rolling(50, min_periods=10).mean().reindex(chart_slice.index)
        sma20_list = [round(float(p), px_prec) if pd.notna(p) and np.isfinite(p) else None for p in sma20_series]
        sma50_list = [round(float(p), px_prec) if pd.notna(p) and np.isfinite(p) else None for p in sma50_series]
        volume_list = [int(safe_float(v, 0.0)) for v in chart_slice['Volume']]
        
        # Next projected date (1 business day after last date)
        try:
            last_dt = chart_slice.index[-1]
            next_dt = last_dt + pd.tseries.offsets.BDay(1)
            next_date_str = next_dt.strftime('%Y-%m-%d')
        except Exception:
            next_date_str = "Next Session"
            
        chart_data = {
            'dates': dates_list,
            'opens': open_list,
            'highs': high_list,
            'lows': low_list,
            'prices': close_list,
            'sma20': sma20_list,
            'sma50': sma50_list,
            'volume': volume_list,
            'next_date': next_date_str,
            'predicted_price': round(predicted_close, 2),
            'range_lower': round(range_lower, 2),
            'range_upper': round(range_upper, 2),
            'predicted_5d_price': round(predicted_5d_price, 2),
            'range_5d_lower': round(range_5d_lower, 2),
            'range_5d_upper': round(range_5d_upper, 2)
        }
        
        # Qualitative Signal Analysis
        bullish_score = bullish_count - bearish_count
        if bullish_score >= 3:
            signal = "STRONG BUY / BULLISH 🟢"
        elif bullish_score >= 1:
            signal = "MODERATE BUY / SLIGHTLY BULLISH 🟢"
        elif bullish_score <= -3:
            signal = "STRONG SELL / BEARISH 🔴"
        elif bullish_score <= -1:
            signal = "MODERATE SELL / SLIGHTLY BEARISH 🔴"
        else:
            signal = "NEUTRAL / CONSOLIDATION 🟡"
            
        return {
            'ticker': ticker,
            'company_name': company_name,
            'sector': sector,
            'industry': industry,
            'currency_code': currency_code,
            'currency_sym': currency_sym,
            'current_price': current_close,
            'predicted_price': predicted_close,
            'predicted_return_pct': pred_return * 100.0,
            'predicted_5d_price': predicted_5d_price,
            'predicted_5d_return_pct': pred_5d_return * 100.0,
            'signal': signal,
            'bullish_count': bullish_count,
            'bearish_count': bearish_count,
            'neutral_count': neutral_count,
            'directional_hit_rate': directional_hit_rate,
            'always_up_baseline': always_up_baseline,
            'mae_model_pct': mae_model_pct,
            'mae_no_change_pct': mae_no_change_pct,
            'mae_linear_pct': ens_1d['mae_linear'] * 100.0,
            'hit_rate_linear': ens_1d['hit_rate_linear'],
            'beats_linear': ens_1d['beats_linear'],
            'feature_importance': ens_1d.get('feature_importance', []),
            'mape': mape,
            'mape_no_change': mape_no_change,
            'n_test': n_test,
            'beats_direction_baseline': beats_direction_baseline,
            'beats_mae_baseline': beats_mae_baseline,
            'beats_baseline': beats_baseline,
            'backtest_series': ens_1d.get('backtest_series', {'dates': [], 'actual': [], 'predicted': []}),
            'confidence_range_lower': range_lower,
            'confidence_range_upper': range_upper,
            'confidence_5d_lower': range_5d_lower,
            'confidence_5d_upper': range_5d_upper,
            'atr': latest_atr,
            'rsi': latest_rsi,
            'stoch_k': latest_stoch_k,
            'stoch_d': latest_stoch_d,
            'adx': latest_adx,
            'cci': latest_cci,
            'williams_r': latest_williams_r,
            'roc_10': latest_roc_10,
            'obv_trend': obv_trend,
            'annualized_volatility_pct': latest_vol,
            'pivot': pivot,
            'support_s1': s1,
            'support_s2': s2,
            'resistance_r1': r1,
            'resistance_r2': r2,
            'swing_high_20d': recent_high,
            'swing_low_20d': recent_low,
            'market_cap': market_cap,
            'pe_ratio': pe_ratio,
            'week_52_high': week_52_high,
            'week_52_low': week_52_low,
            'beta': beta,
            'dividend_yield': dividend_yield,
            'avg_volume': avg_volume,
            'chart_data': chart_data
        }
        
    except PredictionUpstreamError:
        raise
    except Exception as e:
        logger.exception("Prediction failed for ticker %s", ticker)
        raise PredictionUpstreamError(f"Upstream market data or model error for '{ticker}': {e}") from e

def format_prediction_report(res: Dict[str, Any]) -> str:
    """Creates a formatted ASCII analysis card for terminal output."""
    cs = res['currency_sym']
    arrow = "▲" if res['predicted_return_pct'] >= 0 else "▼"
    sign = "+" if res['predicted_return_pct'] >= 0 else ""
    
    arrow_5d = "▲" if res.get('predicted_5d_return_pct', 0) >= 0 else "▼"
    sign_5d = "+" if res.get('predicted_5d_return_pct', 0) >= 0 else ""
    
    # Format Market Cap
    mcap_str = "N/A"
    if res.get('market_cap'):
        mcap = res['market_cap']
        if res['currency_code'] == 'INR':
            mcap_str = f"₹{mcap/1e12:.2f} Lakh Cr" if mcap >= 1e12 else f"₹{mcap/1e7:.2f} Cr"
        else:
            mcap_str = f"${mcap/1e12:.2f}T" if mcap >= 1e12 else (f"${mcap/1e9:.2f}B" if mcap >= 1e9 else f"${mcap:,.0f}")

    pe_str = f"{res['pe_ratio']:.2f}" if res.get('pe_ratio') else "N/A"
    high52_str = f"{cs}{res['week_52_high']:,.2f}" if res.get('week_52_high') else "N/A"
    low52_str = f"{cs}{res['week_52_low']:,.2f}" if res.get('week_52_low') else "N/A"

    report = f"""
{'='*70}
📊 QUANTITATIVE PREDICTION & ANALYSIS REPORT
{'='*70}
Company:       {res['company_name']} ({res['ticker']})
Sector / Ind:  {res['sector']} | {res['industry']}
Market / Curr: {res['currency_code']} ({cs})

💵 Current Price:           {cs}{res['current_price']:,.2f}
🎯 1-Day Next Close:        {cs}{res['predicted_price']:,.2f} ({arrow} {sign}{res['predicted_return_pct']:.2f}%)
🌊 5-Day Swing Target:      {cs}{res.get('predicted_5d_price', res['predicted_price']):,.2f} ({arrow_5d} {sign_5d}{res.get('predicted_5d_return_pct', 0):.2f}%)
🚦 Overall Signal:          {res['signal']}
⚖️ Consensus Setup:         {res.get('bullish_count', 0)} Buy | {res.get('neutral_count', 0)} Neutral | {res.get('bearish_count', 0)} Sell

🛡️ 1-Day 95% Corridor:      {cs}{res['confidence_range_lower']:,.2f}  ───►  {cs}{res['confidence_range_upper']:,.2f}
📈 Directional Hit Rate:    {res['directional_hit_rate']:.1f}% (Out-of-sample Win Rate)
📉 Model Price Error (MAPE): {res['mape']:.2f}%

[ FUNDAMENTALS & VALUATION ]
• Market Capitalization:   {mcap_str}
• P/E Ratio:               {pe_str}
• 52-Week Range:           {low52_str}  ───►  {high52_str}
• Volatility Beta:         {f"{res['beta']:.2f}" if res.get('beta') is not None else 'N/A'}

[ TECHNICAL CONTEXT & PIVOTS ]
• RSI (14-day):            {res['rsi']:.1f} ({'Oversold' if res['rsi'] < 30 else 'Overbought' if res['rsi'] > 70 else 'Neutral'})
• Stochastic (%K / %D):    {res.get('stoch_k', 50):.1f} / {res.get('stoch_d', 50):.1f}
• Daily True Range (ATR):  {cs}{res['atr']:,.2f} (Annual Vol: {res['annualized_volatility_pct']:.1f}%)
• Resistance Ladder:       R2: {cs}{res.get('resistance_r2', res['resistance_r1']*1.02):,.2f} | R1: {cs}{res['resistance_r1']:,.2f}
• Pivot Point:             {cs}{res.get('pivot', res['current_price']):,.2f}
• Support Ladder:          S1: {cs}{res['support_s1']:,.2f} | S2: {cs}{res.get('support_s2', res['support_s1']*0.98):,.2f}

ℹ️ MATHEMATICAL & MARKET REALITY:
No algorithm can guarantee 100% price accuracy due to market stochasticity,
sudden macro events, and news flow. This tool uses a 4-model walk-forward ensemble
(RandomForest, ExtraTrees, Huber GradientBoosting, Ridge) to compute expected returns,
empirical [2.5%, 97.5%] intervals, and directional baselines.
{'='*70}
"""
    return report

