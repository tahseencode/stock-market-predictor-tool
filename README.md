# 📈 MarketPulse Terminal (Equities & Crypto Predictor)

**A quantitative stock and cryptocurrency forecasting platform for Indian (NSE/BSE), US (NYSE/NASDAQ), and 24/7 Crypto markets, with a FastAPI web dashboard, CLI, and analyst copilot.**

MarketPulse pulls daily market data via `yfinance`, builds 28 stationary technical features, and runs a 4-model recency-weighted ensemble (`RandomForestRegressor`, `ExtraTreesRegressor`, Huber `GradientBoostingRegressor`, and `Ridge`) evaluated with 5-fold walk-forward `TimeSeriesSplit` (`gap=max(horizon, 5)`). Every ticker's out-of-sample hit rate and return MAE are compared directly against **Always-Up** and **No-Change ("tomorrow = today")** baselines, and the ML vote is disabled whenever it does not beat both baselines.

Supports **Indian markets** (NSE, BSE, NIFTY 50, SENSEX in ₹), **US markets** (NYSE, NASDAQ, S&P 500 in $), and **Cryptocurrencies** (BTC, ETH, SOL, BNB, XRP, DOGE, etc. in $).

<!-- Add a screenshot of the dashboard here, e.g. ![QuantPulse dashboard](docs/dashboard.png) -->

---

## ✨ Features

- **Multi-market search**: autocomplete and auto-detection for Indian and US tickers (Indian symbols get `.NS` appended automatically and show prices in ₹; US symbols show $).
- **Interactive charts**: switch between `1M`, `3M`, `6M`, `1Y` and `ALL`, with SMA 20, SMA 50, volume bars and the next-session forecast plotted on the same chart.
- **Two forecast horizons**: a **1-day next close target** and a **5-day swing target**, each with an empirical 95% confidence corridor (`[2.5%, 97.5%]` walk-forward out-of-sample residual quantiles).
- **Fundamentals at a glance**: market cap (₹ Lakh Cr / $ Trillion), P/E ratio, beta, dividend yield, and a 52-week range bar showing where the current price sits.
- **Technical indicators**: RSI (14) with overbought/oversold zones, Stochastic Oscillator (%K, %D), daily ATR, volatility %, and a pivot point ladder (R2, R1, Pivot, S1, S2).
- **Consensus score**: a quick tally of bullish, neutral and bearish signals across moving averages and oscillators.
- **Response caching**: results are cached in memory for 1 hour with per-ticker stampede locking, so repeat and concurrent lookups return quickly without redundant retraining.
- **AI analyst chat**: a chat drawer in the dashboard (and a terminal chat mode) powered by Google Gemini, with a local quantitative fallback, for asking about valuation, explaining a forecast, or working out stop-loss levels.

---

## 🧠 How it works

1. **Data**: historical prices and fundamentals are fetched from Yahoo Finance through `yfinance`, so they can be delayed and are only as good as that source.
2. **Features**: the model trains on *stationary* features (returns, ratios and normalized indicators) rather than raw prices. Raw prices are non-stationary, and predicting them directly is a common way to end up with a model that looks accurate but is really just echoing yesterday's close.
3. **Models & Walk-Forward Validation**: a 4-model ensemble (`RandomForest`, `ExtraTrees`, Huber `GradientBoosting`, `Ridge`) is evaluated using 5-fold `TimeSeriesSplit` with `gap=max(horizon, 5)` so multi-day labels never leak into the test window.
4. **Honest Baselines & Empirical Intervals**: model directional hit rate and return MAE are shown side-by-side with the **Always-Up** and **No-Change** baselines (`n_test` OOS days), and the 95% confidence corridor is computed from empirical out-of-sample residual quantiles (`[2.5%, 97.5%]`). If a ticker's model does not beat both baselines, the UI flags it and disables the ML signal vote.

---

## ⚠️ Read this before trusting any prediction

> **Can any algorithm guarantee accurate price prediction? No.**
>
> Under the *Efficient Market Hypothesis* and *Random Walk Theory*, price moves are largely driven by things nobody can forecast: earnings surprises, central bank decisions (RBI, US Federal Reserve), geopolitical events, macro shocks and plain human sentiment.
>
> A model that claims "100% accuracy" is almost always suffering from data leakage or overfitting to historical noise.
>
> What serious quantitative work aims for instead is a small **statistical edge**, an **expected value**, a **confidence range**, and a sensible **risk-to-reward ratio**, not a single confident guess.

QuantPulse is built in that spirit. Treat the forecasts as one input among many, not as a signal to trade on.

---

## 🛠️ Installation

```bash
# Clone the repository
git clone https://github.com/tahseencode/stock-market-predictor-tool.git
cd stock-market-predictor-tool

# (Recommended) create a virtual environment
python -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Optional: enable Gemini & configure Admin Auth

The analyst chat works without any setup using the local quantitative fallback. To use Google Gemini or customize the admin account in production, set environment variables:

```bash
export GEMINI_API_KEY="your-key-here"
export ADMIN_USERNAME="admin"
export ADMIN_PASSWORD="your-strong-password"
export MP_SESSION_SECRET="your-random-hex-secret"
```

Never commit keys or secrets to the repo.

---

## 🚀 Usage

### 1. Web dashboard (recommended)

```bash
python app.py
```

Then open **[http://localhost:8000](http://localhost:8000)** in your browser.

### 2. CLI analysis

Get a full analysis for any ticker or company name straight in your terminal:

```bash
# Indian stocks (auto-appends .NS, prices in ₹)
python ai.py --ticker "Reliance"
python ai.py --ticker "TCS"
python ai.py --ticker "Tata Motors"
python ai.py --ticker "NIFTY 50"

# US stocks (prices in $)
python ai.py --ticker "Apple"
python ai.py --ticker "NVDA"
python ai.py --ticker "BRK.B"
python ai.py --ticker "S&P 500"
```

### 3. Terminal chatbot

```bash
python ai.py
```

### 4. Deploy to Vercel

The repository includes [`vercel.json`](vercel.json) and [`api/index.py`](api/index.py) for zero-config Vercel Serverless deployment:

1. Push to GitHub and import the repository in **Vercel** (Framework Preset: **Other**).
2. *(Optional)* Set environment variables in Vercel Project Settings:
   - `GEMINI_API_KEY` — enable Gemini-powered analyst chat
   - `ADMIN_USERNAME` & `ADMIN_PASSWORD` — customize the admin login
   - `MP_SESSION_SECRET` — persistent HMAC signing key across serverless cold starts
3. Deploy — all routes (`/`, `/static/*`, `/api/*`, `/robots.txt`, `/sitemap.xml`) are served automatically.

---

## 🔌 API

The dashboard talks to these FastAPI endpoints, which you can also call directly:

| Endpoint | Purpose |
| --- | --- |
| `/api/predict` | Forecasts, walk-forward baselines, indicators, and fundamentals for an equity ticker |
| `/api/crypto/{symbol}` | Multi-day crypto forecast (`1–30` days), empirical bounds, and chart history |
| `/api/chat` | Ask the AI analyst a question (server-side context lookup, rate-limited) |
| `/api/search` | Ticker and company-name autocomplete |
| `/api/auth/login` & `/api/auth/register` | Normal user & Admin login/registration (`HttpOnly` session cookie) |
| `/api/admin/overview` & `/api/admin/cache/clear` | Admin-only telemetry, user management, and cache flush |
| `/api/health`, `/robots.txt`, `/sitemap.xml` | Deployment healthcheck and SEO crawler endpoints |

FastAPI also serves interactive docs at `http://localhost:8000/docs` while the server is running.

---

## ⚙️ Project structure

```text
stock-market-predictor-tool/
├── app.py              # FastAPI server, 1h TTL cache with stampede locks, auth, SEO & REST API
├── ai.py               # Equity prediction engine: 28 stationary features, 4-model TimeSeriesSplit ensemble, CLI
├── crypto.py           # Crypto prediction engine: multi-day forecasts & 131+ coin aliases
├── auth.py             # SQLite user store, PBKDF2-SHA256 hashing & HMAC session cookies
├── requirements.txt    # Python dependencies
├── README.md           # Documentation
└── static/
    ├── index.html      # Unified Equities & Crypto dashboard with SEO metadata & Auth/Admin modals
    ├── style.css       # Self-contained Pure White & Cyber Amethyst (Light/Dark) theme
    └── app.js          # Multi-timeframe & model-vs-actual charts, localStorage watchlists, auth & chat
```

---

## 🧰 Built with

Python · FastAPI · scikit-learn · pandas · yfinance · Chart.js · SQLite · Google Gemini

---

## 🤝 Contributing

Issues and pull requests are welcome. If you're planning something big, like a new model or a new data source, open an issue first so we can talk it through.

---

## 🛡️ Disclaimer

MarketPulse Terminal is for educational and research purposes only. It is not financial, investment, or trading advice. Markets carry real risk, so do your own research and only risk what you can afford to lose.