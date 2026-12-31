"""
Advanced Quantitative Stock Predictor AI
Supports US Markets (NYSE, NASDAQ, S&P 500) and Indian Markets (NSE, BSE, NIFTY 50, SENSEX).

Features:
- Dual-market symbol resolution with automatic currency detection (₹ INR / $ USD)
- Multi-feature quantitative technical analysis (RSI, MACD, Bollinger Bands, ATR, SMAs)
- Ensemble Machine Learning (Random Forest + Gradient Boosting Regressor)
- Return-based stationary modeling (avoids non-stationary autoregressive traps)
- Expected Price, Directional Hit Rate (Win %), 95% Confidence Corridor, Support & Resistance
- Integration with Google Gemini (via google.genai or google.generativeai) + Built-in offline analyst
"""

import sys
import os
import re 
import argparse
import logging
import warnings
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Dict, Any, Optional, Tuple

logger = logging.getLogger(__name__)


class PredictionUpstreamError(RuntimeError):
    """Raised when an upstream market data fetch or model computation fails unexpectedly."""
    pass

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor,
    ExtraTreesRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# Use writable /tmp cache for yfinance on serverless platforms like Vercel
if os.environ.get("VERCEL"):
    try:
        yf.set_tz_cache_location("/tmp/py-yfinance")
    except Exception:
        pass

_YF_SESSION = requests.Session()
_YF_SESSION.headers.update({
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json",
})


def fetch_yahoo_ohlc_fast(
    ticker: str,
    range_str: str = "3y",
    interval: str = "1d",
    timeout: float = 5.0,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Fast direct Yahoo Finance v8 chart API fetch using a persistent keep-alive
    Session (~150-400ms vs ~5s yfinance crumb overhead), with yfinance fallback.
    """
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    try:
        resp = _YF_SESSION.get(
            url,
            params={"range": range_str, "interval": interval, "includePrePost": "false"},
            timeout=timeout,
        )
        if resp.status_code == 200:
            data = resp.json()
            res_list = (data.get("chart") or {}).get("result") or []
            if res_list:
                res = res_list[0]
                meta = res.get("meta") or {}
                ts = res.get("timestamp") or []
                quotes = ((res.get("indicators") or {}).get("quote") or [{}])[0]
                if ts and quotes.get("close"):
                    idx = pd.to_datetime(ts, unit="s", utc=True).tz_convert(None)
                    df = pd.DataFrame(
                        {
                            "Open": quotes.get("open"),
                            "High": quotes.get("high"),
                            "Low": quotes.get("low"),
                            "Close": quotes.get("close"),
                            "Volume": quotes.get("volume"),
                        },
                        index=idx,
                    )
                    df = df.dropna(subset=["Close"])
                    df["Open"] = df["Open"].fillna(df["Close"])
                    df["High"] = df["High"].fillna(df["Close"])
                    df["Low"] = df["Low"].fillna(df["Close"])
                    df["Volume"] = df["Volume"].fillna(0)
                    if not df.empty:
                        return df, meta
    except Exception:
        pass

    # Fallback to yfinance
    tk = yf.Ticker(ticker)
    hist = tk.history(period=range_str, interval=interval)
    if hist is None or hist.empty:
        hist = yf.download(ticker, period=range_str, interval=interval, progress=False)
    return (hist if hist is not None else pd.DataFrame()), {}

# ---------------------------------------------------------
# Known Market Aliases (Indian & US Equities / Indices)
# ---------------------------------------------------------
POPULAR_ALIASES = {
    # Indian Indices
    "nifty": "^NSEI",
    "nifty 50": "^NSEI",
    "nifty50": "^NSEI",
    "^nsei": "^NSEI",
    "bank nifty": "^NSEBANK",
    "banknifty": "^NSEBANK",
    "^nsebank": "^NSEBANK",
    "sensex": "^BSESN",
    "bse sensex": "^BSESN",
    "^bsesn": "^BSESN",
    "midcap nifty": "^NSEMDCP50",
    
    # Top Indian Equities (NSE)
    "reliance": "RELIANCE.NS",
    "reliance industries": "RELIANCE.NS",
    "tcs": "TCS.NS",
    "tata consultancy": "TCS.NS",
    "tata consultancy services": "TCS.NS",
    "hdfc": "HDFCBANK.NS",
    "hdfc bank": "HDFCBANK.NS",
    "hdfcbank": "HDFCBANK.NS",
    "infosys": "INFY.NS",
    "infy": "INFY.NS",
    "icici": "ICICIBANK.NS",
    "icici bank": "ICICIBANK.NS",
    "icicibank": "ICICIBANK.NS",
    "sbi": "SBIN.NS",
    "sbin": "SBIN.NS",
    "state bank of india": "SBIN.NS",
    "state bank": "SBIN.NS",
    "tata motors": "TMCV.NS",
    "tatamotors": "TMCV.NS",
    "tmcv": "TMCV.NS",
    "tmpv": "TMPV.NS",
    "tata motors pass": "TMPV.NS",
    "tata steel": "TATASTEEL.NS",
    "tatasteel": "TATASTEEL.NS",
    "tata power": "TATAPOWER.NS",
    "tatapower": "TATAPOWER.NS",
    "bharti airtel": "BHARTIARTL.NS",
    "airtel": "BHARTIARTL.NS",
    "bhartiartl": "BHARTIARTL.NS",
    "itc": "ITC.NS",
    "hindustan unilever": "HINDUNILVR.NS",
    "hul": "HINDUNILVR.NS",
    "hindunilvr": "HINDUNILVR.NS",
    "l&t": "LT.NS",
    "larsen": "LT.NS",
    "lt": "LT.NS",
    "larsen & toubro": "LT.NS",
    "kotak": "KOTAKBANK.NS",
    "kotak bank": "KOTAKBANK.NS",
    "kotakbank": "KOTAKBANK.NS",
    "axis bank": "AXISBANK.NS",
    "axis": "AXISBANK.NS",
    "axisbank": "AXISBANK.NS",
    "bajaj finance": "BAJFINANCE.NS",
    "bajfinance": "BAJFINANCE.NS",
    "bajaj finserv": "BAJFINSV.NS",
    "bajfinsv": "BAJFINSV.NS",
    "maruti": "MARUTI.NS",
    "maruti suzuki": "MARUTI.NS",
    "wipro": "WIPRO.NS",
    "titan": "TITAN.NS",
    "sun pharma": "SUNPHARMA.NS",
    "sunpharma": "SUNPHARMA.NS",
    "asian paints": "ASIANPAINT.NS",
    "asianpaint": "ASIANPAINT.NS",
    "adani enterprises": "ADANIENT.NS",
    "adanient": "ADANIENT.NS",
    "adani ports": "ADANIPORTS.NS",
    "adaniports": "ADANIPORTS.NS",
    "adani power": "ADANIPOWER.NS",
    "adanipower": "ADANIPOWER.NS",
    "zomato": "ETERNAL.NS",
    "eternal": "ETERNAL.NS",
    "paytm": "PAYTM.NS",
    "one97": "PAYTM.NS",
    "suzlon": "SUZLON.NS",
    "bel": "BEL.NS",
    "bharat electronics": "BEL.NS",
    "hal": "HAL.NS",
    "hindustan aeronautics": "HAL.NS",
    "mrf": "MRF.NS",
    "irctc": "IRCTC.NS",
    "coal india": "COALINDIA.NS",
    "coalindia": "COALINDIA.NS",
    "ongc": "ONGC.NS",
    "ntpc": "NTPC.NS",
    "power grid": "POWERGRID.NS",
    "powergrid": "POWERGRID.NS",
    "jsw steel": "JSWSTEEL.NS",
    "jswsteel": "JSWSTEEL.NS",
    "vedanta": "VEDL.NS",
    "vedl": "VEDL.NS",
    "eicher motors": "EICHERMOT.NS",
    "eichermot": "EICHERMOT.NS",
    "hero motocorp": "HEROMOTOCO.NS",
    "heromotoco": "HEROMOTOCO.NS",
    "dr reddy": "DRREDDY.NS",
    "drreddy": "DRREDDY.NS",
    "cipla": "CIPLA.NS",
    "apollo hospitals": "APOLLOHOSP.NS",
    "apollohosp": "APOLLOHOSP.NS",
    "ultratech cement": "ULTRACEMCO.NS",
    "ultracemco": "ULTRACEMCO.NS",
    "grasim": "GRASIM.NS",
    "trent": "TRENT.NS",
    "dmart": "DMART.NS",
    "avenue supermarts": "DMART.NS",
    "varun beverages": "VBL.NS",
    "vbl": "VBL.NS",
    "bhel": "BHEL.NS",
    "pnb": "PNB.NS",
    "punjab national bank": "PNB.NS",
    "bank of baroda": "BANKBARODA.NS",
    "bankbaroda": "BANKBARODA.NS",
    "jio financial": "JIOFIN.NS",
    "jiofin": "JIOFIN.NS",
    "hcl tech": "HCLTECH.NS",
    "hcltech": "HCLTECH.NS",
    "tech mahindra": "TECHM.NS",
    "techm": "TECHM.NS",
    "ltimindtree": "LTIM.NS",
    "ltim": "LTIM.NS",
    "indusind bank": "INDUSINDBK.NS",
    "indusindbk": "INDUSINDBK.NS",
    "nestle": "NESTLEIND.NS",
    "nestle india": "NESTLEIND.NS",
    "britannia": "BRITANNIA.NS",
    "tata consumer": "TATACONSUM.NS",
    "tataconsum": "TATACONSUM.NS",
    "mahindra": "M&M.NS",
    "m&m": "M&M.NS",
    "bajaj auto": "BAJAJ-AUTO.NS",
    "hindalco": "HINDALCO.NS",
    "divis lab": "DIVISLAB.NS",
    "divislab": "DIVISLAB.NS",
    "lupin": "LUPIN.NS",
    "biocon": "BIOCON.NS",
    "aurobindo": "AUROPHARMA.NS",
    "pidilite": "PIDILITIND.NS",
    "havells": "HAVELLS.NS",
    "voltas": "VOLTAS.NS",
    "dixon": "DIXON.NS",
    "polycab": "POLYCAB.NS",
    "indigo": "INDIGO.NS",
    "interglobe": "INDIGO.NS",
    "nykaa": "NYKAA.NS",
    "policybazaar": "POLICYBZR.NS",
    "delhivery": "DELHIVERY.NS",
    "swiggy": "SWIGGY.NS",
    "ola electric": "OLAELEC.NS",
    "sail": "SAIL.NS",
    "nmdc": "NMDC.NS",
    "gail": "GAIL.NS",
    "ioc": "IOC.NS",
    "indian oil": "IOC.NS",
    "bpcl": "BPCL.NS",
    "hpcl": "HINDPETRO.NS",
    "nhpc": "NHPC.NS",
    "sjvn": "SJVN.NS",
    "ireda": "IREDA.NS",
    "irfc": "IRFC.NS",
    "rvnl": "RVNL.NS",
    "mazagon dock": "MAZDOCK.NS",
    "cochin shipyard": "COCHINSHIP.NS",
    "hdfc life": "HDFCLIFE.NS",
    "sbi life": "SBILIFE.NS",
    "canara bank": "CANBK.NS",
    "union bank": "UNIONBANK.NS",
    "indian bank": "INDIANB.NS",
    "yes bank": "YESBANK.NS",
    "idfc first bank": "IDFCFIRSTB.NS",
    "federal bank": "FEDERALBNK.NS",
    "bandhan bank": "BANDHANBNK.NS",
    "shriram finance": "SHRIRAMFIN.NS",
    "cholamandalam": "CHOLAFIN.NS",
    "muthoot finance": "MUTHOOTFIN.NS",
    "dlf": "DLF.NS",
    "lodha": "LODHA.NS",
    "godrej properties": "GODREJPROP.NS",
    "oberoi realty": "OBEROIRLTY.NS",
    "indian hotels": "INDHOTEL.NS",
    "abb": "ABB.NS",
    "siemens": "SIEMENS.NS",
    "cummins": "CUMMINSIND.NS",
    "bharat forge": "BHARATFORG.NS",
    "srf": "SRF.NS",
    "upl": "UPL.NS",
    "dabur": "DABUR.NS",
    "marico": "MARICO.NS",
    "godrej consumer": "GODREJCP.NS",
    "colgate": "COLPAL.NS",
    "persistent": "PERSISTENT.NS",
    "coforge": "COFORGE.NS",
    "mphasis": "MPHASIS.NS",
    "tata elxsi": "TATAELXSI.NS",
    "kpit": "KPITTECH.NS",
    "naukri": "NAUKRI.NS",
    "info edge": "NAUKRI.NS",
    
    # US Indices
    "sp500": "^GSPC",
    "s&p 500": "^GSPC",
    "s&p": "^GSPC",
    "spy": "SPY",
    "nasdaq": "^IXIC",
    "qqq": "QQQ",
    "dow": "^DJI",
    "dow jones": "^DJI",
    "dia": "DIA",
    "russell": "IWM",
    "iwm": "IWM",
    
    # Top US Equities
    "apple": "AAPL",
    "aapl": "AAPL",
    "microsoft": "MSFT",
    "msft": "MSFT",
    "google": "GOOGL",
    "googl": "GOOGL",
    "goog": "GOOG",
    "alphabet": "GOOGL",
    "amazon": "AMZN",
    "amzn": "AMZN",
    "nvidia": "NVDA",
    "nvda": "NVDA",
    "tesla": "TSLA",
    "tsla": "TSLA",
    "meta": "META",
    "facebook": "META",
    "netflix": "NFLX",
    "nflx": "NFLX",
    "amd": "AMD",
    "intel": "INTC",
    "intc": "INTC",
    "broadcom": "AVGO",
    "avgo": "AVGO",
    "qualcomm": "QCOM",
    "qcom": "QCOM",
    "tsmc": "TSM",
    "tsm": "TSM",
    "berkshire": "BRK-B",
    "berkshire hathaway": "BRK-B",
    "brk.b": "BRK-B",
    "brk-b": "BRK-B",
    "brkb": "BRK-B",
    "jpmorgan": "JPM",
    "jpm": "JPM",
    "visa": "V",
    "walmart": "WMT",
    "wmt": "WMT",
    "costco": "COST",
    "cost": "COST",
    "palantir": "PLTR",
    "pltr": "PLTR",
    "coinbase": "COIN",
    "coin": "COIN",
    "uber": "UBER",
    "airbnb": "ABNB",
    "abnb": "ABNB",
    "disney": "DIS",
    "dis": "DIS",
    "coca cola": "KO",
    "ko": "KO",
    "pepsi": "PEP",
    "pep": "PEP",
    "bank of america": "BAC",
    "bac": "BAC",
    "goldman sachs": "GS",
    "gs": "GS",
    "morgan stanley": "MS",
    "citigroup": "C",
    "wells fargo": "WFC",
    "wfc": "WFC",
    "mastercard": "MA",
    "american express": "AXP",
    "amex": "AXP",
    "paypal": "PYPL",
    "pypl": "PYPL",
    "shopify": "SHOP",
    "shop": "SHOP",
    "snowflake": "SNOW",
    "snow": "SNOW",
    "crowdstrike": "CRWD",
    "crwd": "CRWD",
    "palo alto": "PANW",
    "panw": "PANW",
    "datadog": "DDOG",
    "ddog": "DDOG",
    "servicenow": "NOW",
    "salesforce": "CRM",
    "crm": "CRM",
    "adobe": "ADBE",
    "adbe": "ADBE",
    "oracle": "ORCL",
    "orcl": "ORCL",
    "ibm": "IBM",
    "cisco": "CSCO",
    "csco": "CSCO",
    "arm": "ARM",
    "micron": "MU",
    "applied materials": "AMAT",
    "amat": "AMAT",
    "asml": "ASML",
    "texas instruments": "TXN",
    "txn": "TXN",
    "spotify": "SPOT",
    "spot": "SPOT",
    "roblox": "RBLX",
    "rblx": "RBLX",
    "reddit": "RDDT",
    "rddt": "RDDT",
    "rivian": "RIVN",
    "rivn": "RIVN",
    "ford": "F",
    "general motors": "GM",
    "boeing": "BA",
    "lockheed martin": "LMT",
    "lmt": "LMT",
    "caterpillar": "CAT",
    "john deere": "DE",
    "exxon": "XOM",
    "xom": "XOM",
    "chevron": "CVX",
    "cvx": "CVX",
    "johnson & johnson": "JNJ",
    "jnj": "JNJ",
    "eli lilly": "LLY",
    "lly": "LLY",
    "novo nordisk": "NVO",
    "nvo": "NVO",
    "pfizer": "PFE",
    "pfe": "PFE",
    "unitedhealth": "UNH",
    "unh": "UNH",
    "merck": "MRK",
    "mrk": "MRK",
    "abbvie": "ABBV",
    "abbv": "ABBV",
    "procter & gamble": "PG",
    "home depot": "HD",
    "mcdonalds": "MCD",
    "mcd": "MCD",
    "starbucks": "SBUX",
    "sbux": "SBUX",
    "nike": "NKE",
    "nke": "NKE",
    "target": "TGT",
    "tgt": "TGT",
    "voo": "VOO",
    "vti": "VTI",
    "gld": "GLD",
    "gold etf": "GLD",
    "slv": "SLV",
    "tlt": "TLT",
}

def get_currency_symbol(currency_code: str, ticker: str) -> str:
    """Returns currency symbol based on currency code or ticker."""
    if ".NS" in ticker or ".BO" in ticker or currency_code == "INR" or ticker.startswith("^NSE") or ticker.startswith("^BSE"):
        return "₹"
    elif currency_code == "USD" or not currency_code:
        return "$"
    elif currency_code == "EUR":
        return "€"
    elif currency_code == "GBP":
        return "£"
    elif currency_code == "JPY":
        return "¥"
    return f"{currency_code} "

def is_valid_ticker(ticker_sym: str) -> bool:
    """Quick validation to check if symbol has price data on Yahoo Finance."""
    try:
        t = yf.Ticker(ticker_sym)
        hist = t.history(period="3d")
        return not hist.empty
    except Exception:
        return False

def resolve_ticker(query: str, preferred_market: Optional[str] = None) -> Optional[str]:
    """
    Intelligently resolves company names or symbols to a validated Yahoo Finance ticker.
    Handles US and Indian markets with priority awareness.
    """
    raw_q = query.strip()
    if not raw_q:
        return None

    cleaned = raw_q.lower()
    
    # 1. Direct Alias Check
    if cleaned in POPULAR_ALIASES:
        return POPULAR_ALIASES[cleaned]
    
    # 2. Normalized check (strip punctuation and common suffix words)
    cleaned_norm = re.sub(r'\b(stock|share|price|predict|forecast|quote|ltd|limited|inc|corp)\b', '', cleaned).strip()
    if cleaned_norm in POPULAR_ALIASES:
        return POPULAR_ALIASES[cleaned_norm]

    # Handle standard ticker notation quirks (e.g. BRK.B -> BRK-B)
    raw_upper = raw_q.upper().replace("/", "-")
    if "." in raw_upper and not (raw_upper.endswith(".NS") or raw_upper.endswith(".BO")):
        test_dash = raw_upper.replace(".", "-")
        if test_dash.lower() in POPULAR_ALIASES:
            return POPULAR_ALIASES[test_dash.lower()]
        if is_valid_ticker(test_dash):
            return test_dash

    # 3. If user provided explicit Indian exchange suffix (.NS or .BO)
    if raw_upper.endswith(".NS") or raw_upper.endswith(".BO") or raw_upper.startswith("^"):
        if is_valid_ticker(raw_upper):
            return raw_upper
            
    # 4. Indian market bias or query looks like an Indian stock
    is_indian_intent = (
        preferred_market == "in" or
        "india" in cleaned or
        "nse" in cleaned or
        "bse" in cleaned
    )

    if is_indian_intent:
        # Check {raw_upper}.NS first for immediate resolution
        test_ns = f"{raw_upper}.NS"
        if is_valid_ticker(test_ns):
            return test_ns
        test_bo = f"{raw_upper}.BO"
        if is_valid_ticker(test_bo):
            return test_bo

    # 5. Check raw symbol directly if US preference or standard US ticker
    if preferred_market == "us":
        if is_valid_ticker(raw_upper):
            return raw_upper

    # 6. Query Yahoo Finance Search API
    try:
        search_q = cleaned_norm if cleaned_norm else cleaned
        url = f"https://query2.finance.yahoo.com/v1/finance/search?q={requests.utils.quote(search_q)}&quotesCount=10"
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        resp = requests.get(url, headers=headers, timeout=4)
        if resp.status_code == 200:
            data = resp.json()
            quotes = data.get('quotes', [])

            # Filter quotes by exchange and market intent
            indian_candidates = []
            us_candidates = []
            general_candidates = []

            for q in quotes:
                sym = q.get('symbol', '')
                exch = q.get('exchange', '')
                if not sym:
                    continue
                if sym.endswith('.NS') or sym.endswith('.BO') or exch in ['NSI', 'BSE']:
                    indian_candidates.append(sym)
                elif exch in ['NYQ', 'NMS', 'NGM', 'NCM', 'NAS', 'PCX', 'BTS', 'DJI', 'SNP'] or ('.' not in sym and '^' not in sym):
                    us_candidates.append(sym)
                else:
                    general_candidates.append(sym)

            if is_indian_intent:
                candidates_to_try = indian_candidates + general_candidates + us_candidates
            elif preferred_market == "us":
                candidates_to_try = us_candidates + general_candidates + indian_candidates
            else:
                # Neutral / auto-detect: try Indian if company looks Indian or has .NS in top results
                if indian_candidates and quotes[0].get('symbol', '').endswith(('.NS', '.BO')):
                    candidates_to_try = indian_candidates + us_candidates + general_candidates
                else:
                    candidates_to_try = [quotes[0].get('symbol')] + indian_candidates + us_candidates

            for sym in candidates_to_try:
                if sym and is_valid_ticker(sym):
                    return sym

    except Exception:
        pass

    # 7. Final fallback tests: try .NS then raw_upper
    test_ns = f"{raw_upper}.NS"
    if is_valid_ticker(test_ns):
        return test_ns

    if is_valid_ticker(raw_upper):
        return raw_upper

    return None

def safe_float(val: Any, default: float = 0.0) -> float:
    """Converts a numeric value to a finite Python float, returning default on NaN/Inf/None."""
    try:
        f = float(val)
        return f if np.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def calculate_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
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
    'stoch_k', 'stoch_d'
]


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

    last_weights = learned_weights or {"rf": 0.25, "et": 0.25, "gbr": 0.30, "ridge": 0.20}

    m = oos.notna()
    n_test = int(m.sum())
    if n_test == 0:
        return None

    y_oos = y[m]
    p_oos = oos[m]
    resid = y_oos - p_oos

    hit_rate = float((np.sign(p_oos) == np.sign(y_oos)).mean() * 100.0)
    always_up_baseline = float((y_oos > 0).mean() * 100.0)
    mae_model = float(resid.abs().mean())
    mae_no_change = float(y_oos.abs().mean())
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
        "mape": safe_float(mape, 0.0),
        "mape_no_change": safe_float(mape_no_change, 0.0),
        "resid_q": [safe_float(resid_q[0], -0.02), safe_float(resid_q[1], 0.02)],
        "n_test": n_test,
        "beats_direction_baseline": beats_direction_baseline,
        "beats_mae_baseline": beats_mae_baseline,
        "beats_baseline": beats_baseline,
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
                
        df = calculate_technical_indicators(hist)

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

GEMINI_SYSTEM_INSTRUCTION = (
    "You are an elite quantitative financial analyst and stock market AI assistant. "
    "You converse engagingly, professionally, and honestly. You provide clear explanations "
    "of technical indicators (RSI, MACD, Bollinger Bands, ATR), expected price targets, "
    "walk-forward out-of-sample metrics vs Always-Up and No-Change baselines, and empirical "
    "95% prediction corridors for both US and Indian markets. Always emphasize risk management "
    "and never claim guaranteed or 100% accurate predictions."
)

_GEMINI_CACHE: Dict[str, Any] = {"api_key": None, "client": None}


def init_gemini():
    """Initializes and caches a singleton Google Gemini client via the google.genai SDK."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return None, None

    if _GEMINI_CACHE["client"] is not None and _GEMINI_CACHE["api_key"] == api_key:
        return "google.genai", _GEMINI_CACHE["client"]

    try:
        from google import genai
        client = genai.Client(api_key=api_key)
        _GEMINI_CACHE["api_key"] = api_key
        _GEMINI_CACHE["client"] = client
        return "google.genai", client
    except Exception:
        return None, None


def ask_gemini(client_type, client_obj, prompt: str) -> Optional[str]:
    """Sends prompt to Gemini using the google.genai SDK with system_instruction config."""
    if not client_obj or client_type != "google.genai":
        return None
    try:
        from google.genai import types
        cfg = types.GenerateContentConfig(system_instruction=GEMINI_SYSTEM_INSTRUCTION)
        response = client_obj.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=cfg,
        )
        return response.text
    except Exception:
        try:
            from google.genai import types
            cfg = types.GenerateContentConfig(system_instruction=GEMINI_SYSTEM_INSTRUCTION)
            response = client_obj.models.generate_content(
                model="gemini-2.0-flash",
                contents=prompt,
                config=cfg,
            )
            return response.text
        except Exception:
            return None

def run_chat_interface():
    """Interactive chatbot CLI."""
    print("\n" + "="*70)
    print("📈 AI QUANTITATIVE STOCK PREDICTOR (US & INDIAN MARKETS)")
    print("="*70)
    print("Supported: US Stocks (AAPL, TSLA, NVDA), Indian Stocks (Reliance, TCS, HDFC, etc.)")
    print("Indices:   NIFTY 50, SENSEX, S&P 500, NASDAQ")
    print("Commands:  'predict <company>', 'help', or 'quit'")
    print("="*70)
    
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("\nAI: Optional: Enter your Google Gemini API Key for conversational AI explanations")
        print("AI: (Press Enter to continue with built-in Quantitative Analysis Engine)")
        try:
            user_key = input("Enter GEMINI_API_KEY (or Enter to skip): ").strip()
            if user_key:
                os.environ["GEMINI_API_KEY"] = user_key
        except (KeyboardInterrupt, EOFError):
            return

    client_type, gemini_client = init_gemini()
    if gemini_client:
        print(f"AI: Human-like Gemini AI connected successfully ({client_type}).\n")
    else:
        print("AI: Running in High-Performance Local Quantitative Engine mode.\n")

    last_result = None

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nAI: Goodbye! Trade safely.")
            break

        if not user_input:
            continue

        lower = user_input.lower()
        if lower in ['quit', 'exit', 'bye', 'goodbye']:
            print("AI: Goodbye! Trade responsibly and protect your capital.")
            break

        if lower in ['help', 'commands', '?']:
            print("\n💡 Tips:")
            print("• 'predict Reliance' (Indian NSE equity)")
            print("• 'price of Apple' (US NASDAQ equity)")
            print("• 'forecast TCS' or 'predict HDFC Bank'")
            print("• 'predict Nifty 50' or 'forecast S&P 500'")
            print("• 'can you guarantee 100% accuracy?'")
            print("• 'exit' to quit\n")
            continue

        # Check for 100% accuracy inquiry
        if any(w in lower for w in ['100%', 'always correct', 'perfect', 'never lose', 'guarantee']):
            msg = (
                "\n💡 QUANTITATIVE REALITY ON '100% ACCURACY':\n"
                "In financial mathematics and economics (Efficient Market Hypothesis), no system can "
                "consistently predict future stock prices with 100% certainty. Markets are driven by unpredictable "
                "new information: geopolitical shocks, earnings surprises, central bank rate decisions (RBI/Fed), "
                "and human sentiment.\n\n"
                "Professional algorithmic systems do not seek impossible crystal balls; they focus on:\n"
                "1. Statistical edge (achieving 55-65% directional win rates)\n"
                "2. 95% Confidence Corridors (expected price trading range)\n"
                "3. Asymmetric Risk-to-Reward ratios and Stop-Loss management.\n"
            )
            print(msg)
            continue

        # Check for stock query
        is_query = any(k in lower for k in ['predict', 'price', 'stock', 'forecast', 'target', 'analyze'])
        company_query = None

        if is_query:
            match = re.search(r'(?:predict|price of|for|stock|forecast|analyze)\s+([a-zA-Z0-9.\-\s&]+)', user_input, re.IGNORECASE)
            if match:
                raw_c = match.group(1)
                for stop_w in ['stock', 'price', 'please', 'for me', 'today', 'tomorrow']:
                    raw_c = re.sub(rf'\b{stop_w}\b', '', raw_c, flags=re.IGNORECASE)
                company_query = raw_c.strip()

        # If user just typed a single stock ticker/name directly
        if not company_query and len(user_input.split()) <= 3 and not any(w in lower for w in ['hi', 'hello', 'who are you', 'how are you']):
            company_query = user_input.strip()

        if company_query:
            print(f"AI: Analyzing '{company_query}' across Indian and US exchanges...")
            resolved_ticker = resolve_ticker(company_query)
            
            if not resolved_ticker:
                print(f"AI: Could not resolve a valid stock ticker for '{company_query}'. Try using the exact symbol like 'RELIANCE.NS' or 'AAPL'.")
                continue

            print(f"AI: Found symbol: {resolved_ticker}. Training quantitative ensemble on historical market data...")
            try:
                result = predict_stock(resolved_ticker)
            except PredictionUpstreamError as exc:
                print(f"AI: Upstream error while analyzing '{resolved_ticker}': {exc}")
                continue
            
            if result is None:
                print(f"AI: Could not retrieve sufficient historical market data for '{resolved_ticker}'. Please check the symbol and try again.")
                continue

            last_result = result
            report_str = format_prediction_report(result)
            print(report_str)

            if gemini_client:
                prompt = (
                    f"The user asked to analyze {company_query}. Here is the quantitative model output:\n"
                    f"{report_str}\n"
                    f"Explain this forecast conversationally to the user. Mention the expected next price target, "
                    f"the 95% confidence corridor, the directional win rate, and provide practical risk management advice."
                )
                ai_narration = ask_gemini(client_type, gemini_client, prompt)
                if ai_narration:
                    print(f"\nAI (Gemini Analyst):\n{ai_narration}\n")
            continue

        # Conversational fallback
        if gemini_client:
            reply = ask_gemini(client_type, gemini_client, user_input)
            if reply:
                print(f"AI: {reply}")
            else:
                print("AI: I am ready. Try typing 'predict Reliance' or 'predict Apple'.")
        else:
            if any(w in lower for w in ['hi', 'hello', 'hey']):
                print("AI: Hello! I am your Quantitative Stock Predictor. You can ask me to analyze any US or Indian stock (e.g. 'predict Reliance', 'predict Nvidia').")
            elif 'who are you' in lower:
                print("AI: I am an advanced Quantitative Stock Prediction system using Random Forest + Gradient Boosting ensemble modeling, technical indicators (RSI, MACD, Bollinger Bands, ATR), and dual-market support for US and Indian exchanges.")
            else:
                print("AI: Ask me to predict any stock. Examples: 'predict Reliance', 'price of Tesla', 'predict TCS', 'forecast Apple'.")

def main():
    parser = argparse.ArgumentParser(description="Advanced Quantitative Stock Prediction Tool (US & Indian Markets)")
    parser.add_argument("--ticker", type=str, help="Stock symbol or company name (e.g., AAPL, RELIANCE.NS, 'Tata Motors')")
    parser.add_argument("--market", type=str, choices=["us", "in"], help="Market bias ('us' or 'in')")
    parser.add_argument("--details", action="store_true", help="Print full technical analysis details")
    args = parser.parse_args()

    if args.ticker:
        resolved = resolve_ticker(args.ticker, preferred_market=args.market)
        if not resolved:
            print(f"Error: Unable to resolve ticker for '{args.ticker}'")
            sys.exit(1)
        try:
            res = predict_stock(resolved)
        except PredictionUpstreamError as exc:
            print(f"Error: Upstream failure for '{resolved}': {exc}")
            sys.exit(1)
        if not res:
            print(f"Error: Unable to compute prediction for '{resolved}'")
            sys.exit(1)
        print(format_prediction_report(res))
    else:
        run_chat_interface()

if __name__ == "__main__":
    main()
