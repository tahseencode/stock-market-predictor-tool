"""
Market data fetching, ticker resolution, and currency utilities.
"""

import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf

logger = logging.getLogger(__name__)

# Use writable /tmp cache for yfinance on serverless platforms like Vercel
if os.environ.get("VERCEL"):
    try:
        yf.set_tz_cache_location("/tmp/py-yfinance")
    except Exception:
        pass

class PredictionUpstreamError(RuntimeError):
    """Raised when an upstream market data fetch or model computation fails unexpectedly."""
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


_MKT_CTX_CACHE: Dict[str, Tuple[float, pd.DataFrame]] = {}
_MKT_CTX_LOCK = Lock()
_MKT_CTX_TTL = 900  # 15 minutes


def _fetch_cached_series(symbol: str) -> pd.DataFrame:
    now = time.time()
    with _MKT_CTX_LOCK:
        if symbol in _MKT_CTX_CACHE:
            ts, df_cached = _MKT_CTX_CACHE[symbol]
            if now - ts < _MKT_CTX_TTL:
                return df_cached
    df, _ = fetch_yahoo_ohlc_fast(symbol, range_str="3y", interval="1d", timeout=3.0)
    if df is not None and not df.empty:
        with _MKT_CTX_LOCK:
            _MKT_CTX_CACHE[symbol] = (time.time(), df)
    return df if df is not None else pd.DataFrame()


def fetch_market_context(ticker: str, sector: str = "") -> Dict[str, pd.DataFrame]:
    """
    Fetches benchmark index (NIFTY 50 / S&P 500), volatility index (India VIX / VIX),
    and sector index/ETF concurrently with 15-min caching.
    """
    is_in = ".NS" in ticker or ".BO" in ticker or ticker.startswith("^NSE") or ticker.startswith("^BSE")
    bench_sym = "^NSEI" if is_in else "^GSPC"
    vix_sym = "^INDIAVIX" if is_in else "^VIX"

    sec_l = (sector or "").lower()
    if is_in:
        if any(k in sec_l for k in ("bank", "financ")):
            sec_sym = "^NSEBANK"
        elif any(k in sec_l for k in ("tech", "soft", "it")):
            sec_sym = "^CNXIT"
        elif "auto" in sec_l:
            sec_sym = "^CNXAUTO"
        elif any(k in sec_l for k in ("pharma", "health")):
            sec_sym = "^CNXPHARMA"
        elif "energy" in sec_l or "oil" in sec_l:
            sec_sym = "^CNXENERGY"
        else:
            sec_sym = "^NSEI"
    else:
        if "tech" in sec_l:
            sec_sym = "XLK"
        elif "financ" in sec_l:
            sec_sym = "XLF"
        elif "energy" in sec_l:
            sec_sym = "XLE"
        elif "health" in sec_l:
            sec_sym = "XLV"
        elif "consumer" in sec_l:
            sec_sym = "XLY"
        elif "industr" in sec_l:
            sec_sym = "XLI"
        else:
            sec_sym = "^GSPC"

    symbols = list(dict.fromkeys([bench_sym, vix_sym, sec_sym]))
    results: Dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=len(symbols)) as pool:
        futs = {sym: pool.submit(_fetch_cached_series, sym) for sym in symbols}
        for sym, fut in futs.items():
            try:
                results[sym] = fut.result(timeout=3.5)
            except Exception:
                results[sym] = pd.DataFrame()

    return {
        "benchmark": results.get(bench_sym, pd.DataFrame()),
        "vix": results.get(vix_sym, pd.DataFrame()),
        "sector": results.get(sec_sym, pd.DataFrame()),
    }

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


