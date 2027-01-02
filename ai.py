"""
Backward-compatible facade re-exporting from data, features, model, and chat modules.
"""

from data import (
    POPULAR_ALIASES,
    PredictionUpstreamError,
    _YF_SESSION,
    fetch_market_context,
    fetch_yahoo_ohlc_fast,
    get_currency_symbol,
    is_valid_ticker,
    resolve_ticker,
    safe_float,
)
from features import FEATURE_COLS, FEATURE_LABELS, calculate_technical_indicators
from model import (
    _build_ensemble_models,
    _fit_with_weights,
    format_prediction_report,
    predict_stock,
    train_and_predict_ensemble,
)
from chat import (
    GEMINI_SYSTEM_INSTRUCTION,
    ask_gemini,
    init_gemini,
    main,
    run_chat_interface,
)

__all__ = [
    "POPULAR_ALIASES",
    "PredictionUpstreamError",
    "_YF_SESSION",
    "fetch_market_context",
    "fetch_yahoo_ohlc_fast",
    "get_currency_symbol",
    "is_valid_ticker",
    "resolve_ticker",
    "safe_float",
    "FEATURE_COLS",
    "FEATURE_LABELS",
    "calculate_technical_indicators",
    "_build_ensemble_models",
    "_fit_with_weights",
    "format_prediction_report",
    "predict_stock",
    "train_and_predict_ensemble",
    "GEMINI_SYSTEM_INSTRUCTION",
    "ask_gemini",
    "init_gemini",
    "main",
    "run_chat_interface",
]

if __name__ == "__main__":
    main()
