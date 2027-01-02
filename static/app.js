/**
 * MarketPulse Terminal — Application Logic
 * Pure White & Amethyst Edition
 */

let activeStockData = null;
let activeCryptoData = null;
let priceChartInstance = null;
let backtestChartInstance = null;
let cryptoBacktestChartInstance = null;
let fullChartData = null;
let currentTimeframe = "6M";
let currentInterval = { equity: "1d", crypto: "1d" };
let liveTickTimers = { equity: null, crypto: null };
let stockRequestSeq = 0;
let cryptoRequestSeq = 0;
let lastStockQuery = { query: "Reliance", market: "in" };
let lastCryptoQuery = { symbol: "BTC", days: 7 };

// DOM Elements
const searchForm = document.getElementById("searchForm");
const tickerInput = document.getElementById("tickerInput");
const marketFilter = document.getElementById("marketFilter");
const submitBtn = document.getElementById("submitBtn");
const suggestionsDropdown = document.getElementById("suggestionsDropdown");

const loadingState = document.getElementById("loadingState");
const errorBanner = document.getElementById("errorBanner");
const errorMessage = document.getElementById("errorMessage");
const resultsSection = document.getElementById("resultsSection");

// Hero Elements
const tickerBadge = document.getElementById("tickerBadge");
const currencyBadge = document.getElementById("currencyBadge");
const sectorBadge = document.getElementById("sectorBadge");
const companyName = document.getElementById("companyName");
const signalBadge = document.getElementById("signalBadge");
const signalText = document.getElementById("signalText");

// Price Elements
const currentPriceEl = document.getElementById("currentPrice");
const predictedPriceEl = document.getElementById("predictedPrice");
const returnPill = document.getElementById("returnPill");
const returnText = document.getElementById("returnText");

const predicted5dPriceEl = document.getElementById("predicted5dPrice");
const return5dPill = document.getElementById("return5dPill");
const return5dText = document.getElementById("return5dText");

// Fundamentals
const marketCapText = document.getElementById("marketCapText");
const peRatioText = document.getElementById("peRatioText");
const betaText = document.getElementById("betaText");
const divYieldText = document.getElementById("divYieldText");
const low52Text = document.getElementById("low52Text");
const high52Text = document.getElementById("high52Text");
const range52Bar = document.getElementById("range52Bar");

// Corridor & Edge
const rangeLowerText = document.getElementById("rangeLowerText");
const rangeUpperText = document.getElementById("rangeUpperText");
const hitRateText = document.getElementById("hitRateText");
const hitRateBar = document.getElementById("hitRateBar");
const alwaysUpBaselineText = document.getElementById("alwaysUpBaselineText");
const nTestLabel = document.getElementById("nTestLabel");
const maeModelText = document.getElementById("maeModelText");
const maeBaselineText = document.getElementById("maeBaselineText");
const mapeComparisonText = document.getElementById("mapeComparisonText");
const baselineBadge = document.getElementById("baselineBadge");
const volatilityText = document.getElementById("volatilityText");
const atrText = document.getElementById("atrText");

// Consensus
const consensusBadge = document.getElementById("consensusBadge");
const bullishCount = document.getElementById("bullishCount");
const neutralCount = document.getElementById("neutralCount");
const bearishCount = document.getElementById("bearishCount");

// Technical Indicators
const rsiValue = document.getElementById("rsiValue");
const rsiStatus = document.getElementById("rsiStatus");
const stochValue = document.getElementById("stochValue");
const stochStatus = document.getElementById("stochStatus");
const resistanceR2 = document.getElementById("resistanceR2");
const resistanceR1 = document.getElementById("resistanceR1");
const pivotPoint = document.getElementById("pivotPoint");
const supportS1 = document.getElementById("supportS1");
const supportS2 = document.getElementById("supportS2");
const swingLow20d = document.getElementById("swingLow20d");
const swingHigh20d = document.getElementById("swingHigh20d");

// Chat Elements
const chatHistory = document.getElementById("chatHistory");
const chatForm = document.getElementById("chatForm");
const chatInput = document.getElementById("chatInput");

// Crypto Elements
let cryptoChartInstance = null;
let cryptoLoadedOnce = false;
const cryptoForm = document.getElementById("cryptoForm");
const cryptoInput = document.getElementById("cryptoInput");
const cryptoDays = document.getElementById("cryptoDays");
const cryptoPredictBtn = document.getElementById("cryptoPredictBtn");
const cryptoErrorBanner = document.getElementById("cryptoErrorBanner");
const cryptoErrorMessage = document.getElementById("cryptoErrorMessage");
const cryptoLoadingState = document.getElementById("cryptoLoadingState");
const cryptoResults = document.getElementById("cryptoResults");

/* ==========================================================================
   Paper Trading Simulator (localStorage persisted + live /api/tick quotes)
   ========================================================================== */

const PAPER_STORAGE_KEY = "marketpulse_paper_portfolio_v1";
const PAPER_INITIAL_CASH = 100000;
let paperSide = "BUY";
let paperLastQuotes = {};

function loadPaperPortfolio() {
  try {
    const raw = localStorage.getItem(PAPER_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed.cash === "number" && parsed.positions && Array.isArray(parsed.orders)) {
        return parsed;
      }
    }
  } catch (_) {}
  return { cash: PAPER_INITIAL_CASH, realizedPnl: 0, positions: {}, orders: [] };
}

function savePaperPortfolio(state) {
  try {
    localStorage.setItem(PAPER_STORAGE_KEY, JSON.stringify(state));
  } catch (_) {}
}

function formatPaperMoney(n) {
  const num = Number(n) || 0;
  const sign = num < 0 ? "-" : "";
  return `${sign}$${Math.abs(num).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

async function fetchPaperQuote(symbol) {
  const clean = (symbol || "").trim().toUpperCase();
  if (!clean) return null;
  if (activeStockData && activeStockData.ticker.toUpperCase() === clean) {
    paperLastQuotes[clean] = activeStockData.current_price;
    return activeStockData.current_price;
  }
  if (activeCryptoData && activeCryptoData.symbol.toUpperCase() === clean) {
    paperLastQuotes[clean] = activeCryptoData.last_price;
    return activeCryptoData.last_price;
  }
  const res = await fetch(`/api/tick?ticker=${encodeURIComponent(clean)}`);
  if (!res.ok) return null;
  const data = await res.json();
  if (data && data.success && typeof data.price === "number") {
    paperLastQuotes[clean] = data.price;
    return data.price;
  }
  return null;
}

function setPaperFeedback(msg, isError = false) {
  const el = document.getElementById("paperOrderFeedback");
  if (!el) return;
  el.textContent = msg;
  el.className = `paper-feedback ${isError ? "err" : "ok"}`;
  el.style.display = "block";
}

function renderPaperPortfolio() {
  const state = loadPaperPortfolio();
  const posKeys = Object.keys(state.positions);
  let marketValue = 0;
  let unrealizedTotal = 0;
  let costBasisTotal = 0;

  const posBody = document.getElementById("paperPositionsBody");
  if (posBody) {
    if (!posKeys.length) {
      posBody.innerHTML = `<tr><td colspan="7" style="text-align:center; color: var(--text-muted); padding: 18px;">No open paper positions yet. Place a BUY order on the left to start.</td></tr>`;
    } else {
      posBody.innerHTML = posKeys.map((sym) => {
        const pos = state.positions[sym];
        const livePx = paperLastQuotes[sym] || pos.avgPrice;
        const val = pos.qty * livePx;
        const cost = pos.qty * pos.avgPrice;
        const pnl = val - cost;
        const pnlPct = cost > 0 ? (pnl / cost) * 100 : 0;
        marketValue += val;
        unrealizedTotal += pnl;
        costBasisTotal += cost;
        const pnlClass = pnl >= 0 ? "val-up" : "val-down";
        const slTp = [pos.stop ? `SL:${pos.stop}` : "", pos.target ? `TP:${pos.target}` : ""].filter(Boolean).join(" ");
        return `
          <tr>
            <td><strong>${escapeHtml(sym)}</strong>${slTp ? `<div style="font-size:10px;color:var(--text-muted);">${escapeHtml(slTp)}</div>` : ""}</td>
            <td class="mono-num">${pos.qty}</td>
            <td class="mono-num">${formatPaperMoney(pos.avgPrice)}</td>
            <td class="mono-num">${formatPaperMoney(livePx)}</td>
            <td class="mono-num">${formatPaperMoney(val)}</td>
            <td class="mono-num ${pnlClass}">${pnl >= 0 ? "+" : ""}${formatPaperMoney(pnl)} (${pnlPct >= 0 ? "+" : ""}${pnlPct.toFixed(2)}%)</td>
            <td><button type="button" class="tool-btn paper-close-btn" data-close-sym="${escapeHtml(sym)}">Close</button></td>
          </tr>
        `;
      }).join("");

      posBody.querySelectorAll(".paper-close-btn").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const sym = btn.getAttribute("data-close-sym");
          const st = loadPaperPortfolio();
          if (!st.positions[sym]) return;
          await executePaperOrder(sym, "SELL", st.positions[sym].qty, null, null);
        });
      });
    }
  }

  const ordersBody = document.getElementById("paperOrdersBody");
  if (ordersBody) {
    if (!state.orders.length) {
      ordersBody.innerHTML = `<tr><td colspan="7" style="text-align:center; color: var(--text-muted); padding: 18px;">No executed paper trades yet.</td></tr>`;
    } else {
      ordersBody.innerHTML = state.orders.slice(0, 30).map((o) => {
        const sideCol = o.side === "BUY" ? "val-up" : "val-down";
        const pnlStr = o.realizedPnl === null || o.realizedPnl === undefined
          ? "--"
          : `${o.realizedPnl >= 0 ? "+" : ""}${formatPaperMoney(o.realizedPnl)}`;
        return `
          <tr>
            <td class="mono-num" style="font-size:11px;">${escapeHtml(o.time)}</td>
            <td><strong class="${sideCol}">${escapeHtml(o.side)}</strong></td>
            <td><strong>${escapeHtml(o.symbol)}</strong></td>
            <td class="mono-num">${o.qty}</td>
            <td class="mono-num">${formatPaperMoney(o.price)}</td>
            <td class="mono-num">${formatPaperMoney(o.total)}</td>
            <td class="mono-num ${o.realizedPnl > 0 ? "val-up" : o.realizedPnl < 0 ? "val-down" : ""}">${pnlStr}</td>
          </tr>
        `;
      }).join("");
    }
  }

  const totalEquity = state.cash + marketValue;
  const unrPct = costBasisTotal > 0 ? (unrealizedTotal / costBasisTotal) * 100 : 0;

  const eqEl = document.getElementById("paperTotalEquity");
  const cashEl = document.getElementById("paperCashBalance");
  const unrEl = document.getElementById("paperUnrealizedPnl");
  const unrPctEl = document.getElementById("paperUnrealizedPct");
  const realEl = document.getElementById("paperRealizedPnl");
  const cntEl = document.getElementById("paperTradeCount");

  if (eqEl) eqEl.textContent = formatPaperMoney(totalEquity);
  if (cashEl) cashEl.textContent = formatPaperMoney(state.cash);
  if (unrEl) {
    unrEl.textContent = `${unrealizedTotal >= 0 ? "+" : ""}${formatPaperMoney(unrealizedTotal)}`;
    unrEl.className = `metric-tile-value ${unrealizedTotal >= 0 ? "val-up" : "val-down"}`;
  }
  if (unrPctEl) unrPctEl.textContent = `${unrPct >= 0 ? "+" : ""}${unrPct.toFixed(2)}% on open positions`;
  if (realEl) {
    realEl.textContent = `${state.realizedPnl >= 0 ? "+" : ""}${formatPaperMoney(state.realizedPnl)}`;
    realEl.className = `metric-tile-value ${state.realizedPnl >= 0 ? "val-up" : "val-down"}`;
  }
  if (cntEl) cntEl.textContent = `${state.orders.length} executed trades`;
}

async function executePaperOrder(symbol, side, qty, stopLoss, takeProfit) {
  const sym = (symbol || "").trim().toUpperCase();
  const q = Number(qty);
  if (!sym || isNaN(q) || q <= 0) {
    setPaperFeedback("Enter a valid symbol and positive quantity.", true);
    return;
  }

  const quoteEl = document.getElementById("paperQuoteDisplay");
  if (quoteEl) quoteEl.textContent = `Fetching live quote for ${sym}...`;
  const price = await fetchPaperQuote(sym);
  if (!price || price <= 0) {
    setPaperFeedback(`Could not fetch a live quote for "${sym}". Try AAPL, RELIANCE.NS, or BTC-USD.`, true);
    return;
  }
  if (quoteEl) quoteEl.textContent = `Live Quote (${sym}): ${formatPaperMoney(price)}`;

  const state = loadPaperPortfolio();
  const total = q * price;
  const nowStr = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });

  if (side === "BUY") {
    if (total > state.cash) {
      setPaperFeedback(`Insufficient cash: need ${formatPaperMoney(total)}, have ${formatPaperMoney(state.cash)}.`, true);
      return;
    }
    state.cash -= total;
    const prev = state.positions[sym];
    if (prev) {
      const newQty = Number((prev.qty + q).toFixed(6));
      const newAvg = ((prev.qty * prev.avgPrice) + total) / newQty;
      state.positions[sym] = {
        qty: newQty,
        avgPrice: newAvg,
        stop: stopLoss || prev.stop || null,
        target: takeProfit || prev.target || null,
      };
    } else {
      state.positions[sym] = {
        qty: Number(q.toFixed(6)),
        avgPrice: price,
        stop: stopLoss || null,
        target: takeProfit || null,
      };
    }
    state.orders.unshift({ time: nowStr, side: "BUY", symbol: sym, qty: q, price, total, realizedPnl: null });
    savePaperPortfolio(state);
    renderPaperPortfolio();
    setPaperFeedback(`Bought ${q} ${sym} @ ${formatPaperMoney(price)} (${formatPaperMoney(total)}).`);
    return;
  }

  // SELL
  const pos = state.positions[sym];
  if (!pos || pos.qty < q - 1e-8) {
    setPaperFeedback(`Cannot sell ${q} ${sym}: you hold ${pos ? pos.qty : 0}.`, true);
    return;
  }
  const realized = (price - pos.avgPrice) * q;
  state.cash += total;
  state.realizedPnl += realized;
  const rem = Number((pos.qty - q).toFixed(6));
  if (rem <= 1e-6) {
    delete state.positions[sym];
  } else {
    state.positions[sym].qty = rem;
  }
  state.orders.unshift({ time: nowStr, side: "SELL", symbol: sym, qty: q, price, total, realizedPnl: realized });
  savePaperPortfolio(state);
  renderPaperPortfolio();
  setPaperFeedback(`Sold ${q} ${sym} @ ${formatPaperMoney(price)} • Realized P&L: ${realized >= 0 ? "+" : ""}${formatPaperMoney(realized)}.`);
}

function setupPaperTrading() {
  const form = document.getElementById("paperOrderForm");
  if (!form) return;

  const symInput = document.getElementById("paperSymbolInput");
  const qtyInput = document.getElementById("paperQtyInput");
  const quoteBtn = document.getElementById("paperFetchQuoteBtn");
  const quoteEl = document.getElementById("paperQuoteDisplay");
  const refreshBtn = document.getElementById("paperRefreshPricesBtn");
  const resetBtn = document.getElementById("paperResetBtn");

  document.querySelectorAll(".paper-side-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".paper-side-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      paperSide = btn.getAttribute("data-side") || "BUY";
    });
  });

  if (quoteBtn) {
    quoteBtn.addEventListener("click", async () => {
      const sym = symInput.value.trim().toUpperCase();
      if (!sym) return;
      quoteEl.textContent = `Fetching live quote for ${sym}...`;
      const px = await fetchPaperQuote(sym);
      quoteEl.textContent = px ? `Live Quote (${sym}): ${formatPaperMoney(px)}` : `Quote unavailable for "${sym}".`;
    });
  }

  document.querySelectorAll(".paper-quick-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const fixedQty = btn.getAttribute("data-qty");
      const pct = btn.getAttribute("data-pct");
      if (fixedQty) {
        qtyInput.value = fixedQty;
        return;
      }
      if (pct) {
        const sym = symInput.value.trim().toUpperCase();
        const px = paperLastQuotes[sym] || (await fetchPaperQuote(sym));
        if (px && px > 0) {
          const st = loadPaperPortfolio();
          const alloc = st.cash * Number(pct);
          const calcQty = alloc / px;
          qtyInput.value = calcQty >= 1 ? Math.floor(calcQty) : Number(calcQty.toFixed(4));
          quoteEl.textContent = `Live Quote (${sym}): ${formatPaperMoney(px)}`;
        }
      }
    });
  });

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const stopVal = Number(document.getElementById("paperStopInput")?.value);
    const targetVal = Number(document.getElementById("paperTargetInput")?.value);
    await executePaperOrder(
      symInput.value,
      paperSide,
      qtyInput.value,
      stopVal > 0 ? stopVal : null,
      targetVal > 0 ? targetVal : null
    );
  });

  if (refreshBtn) {
    refreshBtn.addEventListener("click", async () => {
      const state = loadPaperPortfolio();
      const syms = Object.keys(state.positions);
      if (!syms.length) return;
      refreshBtn.disabled = true;
      await Promise.all(syms.map((s) => fetchPaperQuote(s)));
      refreshBtn.disabled = false;
      renderPaperPortfolio();
    });
  }

  if (resetBtn) {
    resetBtn.addEventListener("click", () => {
      if (!window.confirm("Reset your paper trading account to $100,000 and clear all positions?")) return;
      savePaperPortfolio({ cash: PAPER_INITIAL_CASH, realizedPnl: 0, positions: {}, orders: [] });
      renderPaperPortfolio();
      setPaperFeedback("Paper trading account reset to $100,000.00.");
    });
  }

  renderPaperPortfolio();
}

/**
 * Initialize Application
 */
document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  initAuth();
  fetchSystemStatus();
  setupModeSwitcher();
  setupEventListeners();
  setupCryptoListeners();
  setupWatchlistStorage();
  setupChartTools();
  setupPaperTrading();
  setupTabNavigation();
  setupKeyboardShortcuts();

  // Deep-link support for SEO URLs (?crypto=BTC&days=7 or ?ticker=Apple&market=us)
  const params = new URLSearchParams(window.location.search);
  const cryptoParam = params.get("crypto");
  const tickerParam = params.get("ticker");
  const marketParam = params.get("market");
  const daysParam = params.get("days");

  if (cryptoParam) {
    const cryptoBtn = document.querySelector('.mode-btn[data-mode="crypto"]');
    if (cryptoBtn) cryptoBtn.click();
    cryptoInput.value = cryptoParam;
    if (daysParam && cryptoDays.querySelector(`option[value="${daysParam}"]`)) {
      cryptoDays.value = daysParam;
    }
    cryptoLoadedOnce = true;
    analyzeCrypto(cryptoParam, cryptoDays.value);
  } else if (tickerParam) {
    tickerInput.value = tickerParam;
    if (marketParam) marketFilter.value = marketParam;
    analyzeStock(tickerParam, marketParam || null);
  } else {
    // Default to Reliance Industries (NSE) on boot
    analyzeStock("Reliance", "in");
  }
});

/**
 * Fetch Backend Status
 */
async function fetchSystemStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    const statusText = document.getElementById("aiStatusText");
    if (statusText) {
      if (data.gemini_connected) {
        statusText.textContent = "Gemini Analyst Online";
      } else {
        statusText.textContent = "Ensemble ML Online";
      }
    }
  } catch (err) {
    console.warn("Status check failed", err);
  }
}

/**
 * Setup Tab Navigation
 */
function setupTabNavigation() {
  const tabButtons = document.querySelectorAll(".tab-btn");
  const tabPanes = document.querySelectorAll(".tab-pane");

  tabButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      tabButtons.forEach((b) => b.classList.remove("active"));
      tabPanes.forEach((p) => p.classList.remove("active"));

      btn.classList.add("active");
      const targetId = btn.getAttribute("data-tab");
      const targetPane = document.getElementById(targetId);
      if (targetPane) {
        targetPane.classList.add("active");
      }

      // Re-trigger chart layout if switching to chart or targets tab
      if (targetId === "tab-chart" && priceChartInstance) {
        priceChartInstance.resize();
      }
      if (targetId === "tab-targets" && backtestChartInstance) {
        backtestChartInstance.resize();
      }
    });
  });
}

/**
 * Setup Global Keyboard Shortcuts
 */
function setupKeyboardShortcuts() {
  document.addEventListener("keydown", (e) => {
    // Pressing '/' focuses search unless already typing in an input
    if (e.key === "/" && document.activeElement !== tickerInput && document.activeElement !== chatInput) {
      e.preventDefault();
      tickerInput.focus();
      tickerInput.select();
    }
  });
}

/**
 * Setup Event Listeners
 */
function setupEventListeners() {
  // Search submit
  searchForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const query = tickerInput.value.trim();
    if (query) {
      hideSuggestions();
      analyzeStock(query, marketFilter.value);
    }
  });

  // Watchlist Quick Chips
  document.querySelectorAll(".quick-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.querySelectorAll(".quick-chip").forEach((c) => c.classList.remove("active"));
      chip.classList.add("active");

      const ticker = chip.getAttribute("data-ticker");
      const market = chip.getAttribute("data-market") || marketFilter.value;
      if (market) marketFilter.value = market;
      tickerInput.value = ticker;
      analyzeStock(ticker, market);
    });
  });

  // Timeframe buttons
  document.querySelectorAll(".timeframe-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".timeframe-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      currentTimeframe = btn.getAttribute("data-tf");
      stopLiveTicks("equity");
      currentInterval.equity = "1d";
      const eqSel = document.getElementById("equityIntervalSelect");
      if (eqSel) eqSel.value = "1d";
      if (activeStockData && activeStockData.chart_data) {
        fullChartData = activeStockData.chart_data;
        renderFilteredChart(fullChartData, activeStockData.currency_sym || "$", currentTimeframe);
      }
    });
  });

  // Candle interval selectors (1s, 2s, 1m, 2m, 5m, 15m, 30m, 1h, 2h, 4h, 1d, 1wk)
  const eqIntervalSel = document.getElementById("equityIntervalSelect");
  if (eqIntervalSel) {
    eqIntervalSel.addEventListener("change", () => switchChartInterval("equity", eqIntervalSel.value));
  }
  const crIntervalSel = document.getElementById("cryptoIntervalSelect");
  if (crIntervalSel) {
    crIntervalSel.addEventListener("change", () => switchChartInterval("crypto", crIntervalSel.value));
  }

  // Hover-prefetch on watchlist pills & crypto chips for instant ms click-open
  document.querySelectorAll(".quick-ticker-btn").forEach((btn) => {
    btn.addEventListener("mouseenter", () => {
      const q = btn.getAttribute("data-query") || btn.textContent.trim();
      const m = btn.getAttribute("data-market") || null;
      if (q) prefetchStock(q, m);
    });
  });
  document.querySelectorAll(".crypto-chip").forEach((chip) => {
    chip.addEventListener("mouseenter", () => {
      const c = chip.getAttribute("data-coin");
      if (c) prefetchCrypto(c, cryptoDays ? cryptoDays.value : 7);
    });
  });

  // Autocomplete debounced input
  let debounceTimeout = null;
  tickerInput.addEventListener("input", () => {
    clearTimeout(debounceTimeout);
    const q = tickerInput.value.trim();
    if (q.length < 2) {
      hideSuggestions();
      return;
    }
    debounceTimeout = setTimeout(() => fetchSuggestions(q), 220);
  });

  // Close suggestions on outside click
  document.addEventListener("click", (e) => {
    if (!searchForm.contains(e.target)) {
      hideSuggestions();
    }
  });

  // Chat submit
  chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const msg = chatInput.value.trim();
    if (msg) {
      sendMessage(msg);
      chatInput.value = "";
    }
  });

  // Chat Prompt Pills
  document.querySelectorAll(".chat-prompt-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const prompt = btn.textContent.trim();
      sendMessage(prompt);
    });
  });
}

/**
 * Fetch Auto-complete Suggestions
 */
async function fetchSuggestions(q) {
  try {
    const res = await fetch(`/api/search?q=${encodeURIComponent(q)}`);
    const data = await res.json();
    if (data.suggestions && data.suggestions.length > 0) {
      renderSuggestions(data.suggestions);
    } else {
      hideSuggestions();
    }
  } catch (e) {
    hideSuggestions();
  }
}

function renderSuggestions(list) {
  suggestionsDropdown.innerHTML = "";
  list.forEach((item) => {
    const div = document.createElement("div");
    div.className = "suggestion-item";
    div.innerHTML = `
      <div class="suggestion-left">
        <span class="suggestion-ticker">${escapeHtml(item.symbol)}</span>
        <span class="suggestion-name">${escapeHtml(item.name)}</span>
      </div>
      <span class="suggestion-badge">${escapeHtml(item.market)}</span>
    `;
    div.addEventListener("click", () => {
      tickerInput.value = item.name;
      const mkt = item.market && item.market.includes("India") ? "in" : "us";
      marketFilter.value = mkt;
      hideSuggestions();
      analyzeStock(item.symbol, mkt);
    });
    suggestionsDropdown.appendChild(div);
  });
  suggestionsDropdown.style.display = "flex";
}

function hideSuggestions() {
  suggestionsDropdown.style.display = "none";
}

const CLIENT_CACHE_PREFIX = "marketpulse_cache_v1_";
const CLIENT_CACHE_TTL_MS = 30 * 60 * 1000;
const CLIENT_CACHE_FRESH_MS = 5 * 60 * 1000;
const inflightPrefetches = new Map();
let idlePrefetchScheduled = false;

function prefetchStock(query, market = null) {
  const cacheKey = `stock:${(query || "").trim().toUpperCase()}:${(market || "auto").toUpperCase()}`;
  const cached = getClientCache(cacheKey);
  if (cached && cached.ageMs < CLIENT_CACHE_FRESH_MS) return Promise.resolve(cached.data);
  if (inflightPrefetches.has(cacheKey)) return inflightPrefetches.get(cacheKey);

  let url = `/api/predict?query=${encodeURIComponent(query)}`;
  if (market) url += `&market=${encodeURIComponent(market)}`;
  const p = fetch(url)
    .then((r) => (r.ok ? r.json() : null))
    .then((res) => {
      if (res && res.success && res.data) {
        setClientCache(cacheKey, res.data);
        return res.data;
      }
      return null;
    })
    .catch(() => null)
    .finally(() => inflightPrefetches.delete(cacheKey));

  inflightPrefetches.set(cacheKey, p);
  return p;
}

function prefetchCrypto(symbol, days = 7) {
  const cacheKey = `crypto:${(symbol || "").trim().toUpperCase()}:${days}`;
  const cached = getClientCache(cacheKey);
  if (cached && cached.ageMs < CLIENT_CACHE_FRESH_MS) return Promise.resolve(cached.data);
  if (inflightPrefetches.has(cacheKey)) return inflightPrefetches.get(cacheKey);

  const p = fetch(`/api/crypto/${encodeURIComponent(symbol)}?days=${encodeURIComponent(days)}`)
    .then((r) => (r.ok ? r.json() : null))
    .then((data) => {
      if (data && data.symbol) {
        setClientCache(cacheKey, data);
        return data;
      }
      return null;
    })
    .catch(() => null)
    .finally(() => inflightPrefetches.delete(cacheKey));

  inflightPrefetches.set(cacheKey, p);
  return p;
}

function scheduleIdlePrefetch() {
  if (idlePrefetchScheduled) return;
  idlePrefetchScheduled = true;
  const run = async () => {
    const queue = [
      () => prefetchStock("TCS", "in"),
      () => prefetchStock("Apple", "us"),
      () => prefetchStock("Nvidia", "us"),
      () => prefetchCrypto("BTC", 7),
    ];
    for (const task of queue) {
      await new Promise((r) => setTimeout(r, 600));
      await task();
    }
  };
  if (typeof window.requestIdleCallback === "function") {
    window.requestIdleCallback(() => run(), { timeout: 2500 });
  } else {
    setTimeout(run, 1500);
  }
}

function getClientCache(key, maxAgeMs = CLIENT_CACHE_TTL_MS) {
  try {
    const raw = localStorage.getItem(CLIENT_CACHE_PREFIX + key);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed.ts !== "number" || !parsed.data) return null;
    const ageMs = Date.now() - parsed.ts;
    if (ageMs > maxAgeMs) return null;
    return { data: parsed.data, ageMs };
  } catch (_) {
    return null;
  }
}

function setClientCache(key, data) {
  const payload = JSON.stringify({ ts: Date.now(), data });
  try {
    localStorage.setItem(CLIENT_CACHE_PREFIX + key, payload);
  } catch (_) {
    try {
      for (let i = localStorage.length - 1; i >= 0; i--) {
        const k = localStorage.key(i);
        if (k && k.startsWith(CLIENT_CACHE_PREFIX)) localStorage.removeItem(k);
      }
      localStorage.setItem(CLIENT_CACHE_PREFIX + key, payload);
    } catch (_) {}
  }
}

/**
 * Core Stock Analysis API Call (with stale-while-revalidate localStorage cache)
 */
async function analyzeStock(query, market = null) {
  stopLiveTicks("equity");
  currentInterval.equity = "1d";
  const eqSelReset = document.getElementById("equityIntervalSelect");
  if (eqSelReset) eqSelReset.value = "1d";
  lastStockQuery = { query, market };
  const reqId = ++stockRequestSeq;
  const cacheKey = `stock:${(query || "").trim().toUpperCase()}:${(market || "auto").toUpperCase()}`;
  const cached = getClientCache(cacheKey);

  hideError();
  if (cached) {
    activeStockData = cached.data;
    fullChartData = activeStockData.chart_data;
    renderStockData(activeStockData);
    hideLoading();
    resultsSection.style.display = "flex";
    if (cached.ageMs < CLIENT_CACHE_FRESH_MS) return;
  } else {
    showLoading();
  }

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 25000);

  try {
    let resultData = null;
    if (inflightPrefetches.has(cacheKey)) {
      resultData = await inflightPrefetches.get(cacheKey);
      clearTimeout(timeoutId);
      if (reqId !== stockRequestSeq) return;
    }

    if (!resultData) {
      let url = `/api/predict?query=${encodeURIComponent(query)}`;
      if (market) url += `&market=${encodeURIComponent(market)}`;

      const res = await fetch(url, { signal: controller.signal });
      clearTimeout(timeoutId);
      const result = await res.json();
      if (reqId !== stockRequestSeq) return; // Ignore stale out-of-order response

      if (!res.ok || !result.success) {
        if (!cached) {
          showError(result.error || `Unable to analyze stock "${query}". Please verify the symbol or company name.`);
          hideLoading();
        }
        return;
      }
      resultData = result.data;
    }

    setClientCache(cacheKey, resultData);
    activeStockData = resultData;
    fullChartData = activeStockData.chart_data;
    renderStockData(activeStockData);
    hideLoading();
    resultsSection.style.display = "flex";
    scheduleIdlePrefetch();

  } catch (err) {
    clearTimeout(timeoutId);
    if (reqId !== stockRequestSeq) return;
    if (!cached) {
      const msg = err.name === "AbortError"
        ? "Request timed out while training models. Click Retry to load from cache."
        : "A network error occurred while connecting to the quantitative backend. Please check server status.";
      showError(msg);
      hideLoading();
    }
  }
}

/**
 * Render Stock Data on Dashboard
 */
function renderStockData(data) {
  const cs = data.currency_sym || "$";
  const isUp = data.predicted_return_pct >= 0;
  const is5dUp = (data.predicted_5d_return_pct || 0) >= 0;

  // Header meta tags
  tickerBadge.textContent = data.ticker;
  currencyBadge.textContent = `${data.currency_code} (${cs})`;
  sectorBadge.textContent = `${data.sector || "Equity"} • ${data.industry || "General"}`;
  companyName.textContent = data.company_name;

  // Sync active watchlist pill
  document.querySelectorAll("#equitiesView .quick-chip").forEach((chip) => {
    const chipTicker = (chip.getAttribute("data-ticker") || "").toLowerCase();
    const fullTicker = (data.ticker || "").toLowerCase();
    const symBase = fullTicker.split(".")[0];
    const compLower = (data.company_name || "").toLowerCase();
    const isMatch = chipTicker === fullTicker || chipTicker === symBase || (chipTicker && compLower.includes(chipTicker));
    chip.classList.toggle("active", isMatch);
  });

  // Dynamic SEO Title & Description
  updateSeoMeta(
    `${data.company_name} (${data.ticker}) Price Forecast & Technicals — MarketPulse`,
    `${data.company_name} (${data.ticker}) current close ${cs}${formatNumber(data.current_price)}, 1-day ML target ${cs}${formatNumber(data.predicted_price)} (${data.predicted_return_pct >= 0 ? "+" : ""}${data.predicted_return_pct.toFixed(2)}%), RSI ${data.rsi.toFixed(1)}, and 95% confidence corridor.`
  );

  // Signal Badge
  signalText.textContent = data.signal.replace(/🟢|🔴|🟡/g, "").trim();
  signalBadge.className = "signal-pill";
  if (data.signal.includes("BUY")) {
    signalBadge.classList.remove("bearish", "neutral");
  } else if (data.signal.includes("SELL")) {
    signalBadge.classList.add("bearish");
  } else {
    signalBadge.classList.add("neutral");
  }

  // Prices (1-Day Model Target)
  currentPriceEl.textContent = `${cs}${formatNumber(data.current_price)}`;
  predictedPriceEl.textContent = `${cs}${formatNumber(data.predicted_price)}`;

  const sign = isUp ? "+" : "";
  returnText.textContent = `${sign}${data.predicted_return_pct.toFixed(2)}%`;
  if (isUp) {
    returnPill.className = "change-pill";
    returnPill.innerHTML = `<i class="fa-solid fa-arrow-trend-up"></i> <span>+${data.predicted_return_pct.toFixed(2)}%</span>`;
    predictedPriceEl.style.color = "var(--neon-green)";
  } else {
    returnPill.className = "change-pill negative";
    returnPill.innerHTML = `<i class="fa-solid fa-arrow-trend-down"></i> <span>${data.predicted_return_pct.toFixed(2)}%</span>`;
    predictedPriceEl.style.color = "var(--magenta)";
  }

  // Prices (5-Day Swing Target)
  if (data.predicted_5d_price) {
    predicted5dPriceEl.textContent = `${cs}${formatNumber(data.predicted_5d_price)}`;
    const sign5d = is5dUp ? "+" : "";
    return5dText.textContent = `${sign5d}${data.predicted_5d_return_pct.toFixed(2)}%`;
    if (is5dUp) {
      return5dPill.className = "change-pill";
      return5dPill.innerHTML = `<span>+${data.predicted_5d_return_pct.toFixed(2)}%</span>`;
      predicted5dPriceEl.style.color = "var(--purple-vibrant)";
    } else {
      return5dPill.className = "change-pill negative";
      return5dPill.innerHTML = `<span>${data.predicted_5d_return_pct.toFixed(2)}%</span>`;
      predicted5dPriceEl.style.color = "var(--magenta)";
    }
  }

  // Fundamentals
  marketCapText.textContent = formatMarketCap(data.market_cap, data.currency_code);
  peRatioText.textContent = data.pe_ratio ? data.pe_ratio.toFixed(2) : "N/A";
  betaText.textContent = data.beta !== null && data.beta !== undefined ? Number(data.beta).toFixed(2) : "N/A";
  divYieldText.textContent = data.dividend_yield ? `${(data.dividend_yield * (data.dividend_yield > 1 ? 1 : 100)).toFixed(2)}%` : "N/A";

  // 52-Week Range Bar
  const high52 = data.week_52_high;
  const low52 = data.week_52_low;
  if (high52 && low52 && high52 > low52) {
    high52Text.textContent = `${cs}${formatNumber(high52)}`;
    low52Text.textContent = `${cs}${formatNumber(low52)}`;
    const rangePct = Math.max(0, Math.min(100, ((data.current_price - low52) / (high52 - low52)) * 100));
    range52Bar.style.left = "0%";
    range52Bar.style.width = `${rangePct}%`;
  } else {
    high52Text.textContent = "--";
    low52Text.textContent = "--";
    range52Bar.style.width = "50%";
  }

  // Corridor (1-Day 95% Confidence Band)
  rangeLowerText.textContent = `${cs}${formatNumber(data.confidence_range_lower)}`;
  rangeUpperText.textContent = `${cs}${formatNumber(data.confidence_range_upper)}`;

  // Quantitative Edge & Walk-Forward Baseline Comparison
  const hit = data.directional_hit_rate || 0;
  const baseUp = data.always_up_baseline || 50;
  const maeM = data.mae_model_pct !== undefined ? data.mae_model_pct : (data.mape || 0);
  const maeNC = data.mae_no_change_pct !== undefined ? data.mae_no_change_pct : (data.mape || 0);
  const nTest = data.n_test || 0;

  hitRateText.textContent = `${hit.toFixed(1)}%`;
  hitRateText.style.color = data.beats_direction_baseline ? "var(--neon-green)" : "var(--amber)";
  hitRateBar.style.width = `${Math.min(100, Math.max(10, hit))}%`;
  alwaysUpBaselineText.textContent = `${baseUp.toFixed(1)}%`;
  nTestLabel.textContent = `Walk-forward OOS (n=${nTest} days)`;

  maeModelText.textContent = `${maeM.toFixed(2)}%`;
  maeModelText.style.color = data.beats_mae_baseline ? "var(--neon-green)" : "var(--magenta)";
  maeBaselineText.textContent = `${maeNC.toFixed(2)}%`;
  mapeComparisonText.textContent = `Price MAPE: ${data.mape.toFixed(2)}% vs ${(data.mape_no_change || data.mape).toFixed(2)}% no-change`;

  const linEl = document.getElementById("linearCompareText");
  if (linEl) {
    if (data.mae_linear_pct !== undefined && data.hit_rate_linear !== undefined) {
      const statusTxt = data.beats_linear
        ? "Ensemble beats Linear Regression"
        : "Simpler Linear Regression matches or beats Ensemble here";
      linEl.textContent = `vs Linear Regression: Ensemble MAE ${maeM.toFixed(2)}% / Hit ${hit.toFixed(1)}% vs Linear MAE ${Number(data.mae_linear_pct).toFixed(2)}% / Hit ${Number(data.hit_rate_linear).toFixed(1)}% — ${statusTxt}`;
      linEl.style.color = data.beats_linear ? "var(--neon-green)" : "var(--amber)";
    } else {
      linEl.textContent = "vs Linear Regression: --";
    }
  }

  const fiList = document.getElementById("featureImportanceList");
  if (fiList) {
    const items = Array.isArray(data.feature_importance) ? data.feature_importance : [];
    if (!items.length) {
      fiList.innerHTML = `<div style="font-size:12px; color:var(--text-muted);">Feature importance unavailable for this symbol.</div>`;
    } else {
      const maxPct = Math.max(...items.map((x) => x.importance_pct || 0), 1);
      fiList.innerHTML = items.map((item) => {
        const w = Math.max(8, Math.round(((item.importance_pct || 0) / maxPct) * 100));
        return `
          <div style="padding: 8px 10px; border: 1px solid var(--border-subtle); border-radius: var(--radius-sm); background: var(--bg-surface-elevated);">
            <div style="display: flex; justify-content: space-between; font-size: 11.5px; font-weight: 600; margin-bottom: 5px;">
              <span>${escapeHtml(item.label || item.feature)}</span>
              <span class="mono-num" style="color: var(--purple-vibrant);">${Number(item.importance_pct).toFixed(1)}%</span>
            </div>
            <div class="meter-track" style="height: 5px;">
              <div class="meter-fill" style="width: ${w}%; background: linear-gradient(90deg, var(--purple-vibrant), var(--neon-green));"></div>
            </div>
          </div>
        `;
      }).join("");
    }
  }

  if (baselineBadge) {
    if (data.beats_baseline) {
      baselineBadge.textContent = `Beats Baselines (n=${nTest})`;
      baselineBadge.style.color = "var(--neon-green)";
      baselineBadge.style.borderColor = "var(--neon-green-border)";
      baselineBadge.style.backgroundColor = "var(--neon-green-bg)";
    } else {
      baselineBadge.textContent = `Does Not Beat Baseline (n=${nTest}) · ML Vote Off`;
      baselineBadge.style.color = "var(--magenta)";
      baselineBadge.style.borderColor = "var(--magenta-border)";
      baselineBadge.style.backgroundColor = "var(--magenta-bg)";
    }
  }

  volatilityText.textContent = `${data.annualized_volatility_pct.toFixed(1)}%`;
  atrText.textContent = `${cs}${formatNumber(data.atr)}`;

  // Technical Consensus
  bullishCount.textContent = data.bullish_count || 0;
  neutralCount.textContent = data.neutral_count || 0;
  bearishCount.textContent = data.bearish_count || 0;

  const score = (data.bullish_count || 0) - (data.bearish_count || 0);
  if (score >= 3) {
    consensusBadge.textContent = "Strong Bullish";
    consensusBadge.style.color = "var(--neon-green)";
  } else if (score >= 1) {
    consensusBadge.textContent = "Bullish Setup";
    consensusBadge.style.color = "var(--neon-green)";
  } else if (score <= -3) {
    consensusBadge.textContent = "Strong Bearish";
    consensusBadge.style.color = "var(--magenta)";
  } else if (score <= -1) {
    consensusBadge.textContent = "Bearish Setup";
    consensusBadge.style.color = "var(--magenta)";
  } else {
    consensusBadge.textContent = "Neutral / Consolidation";
    consensusBadge.style.color = "var(--purple-vibrant)";
  }

  // Technical Indicators: RSI
  rsiValue.textContent = data.rsi.toFixed(1);
  if (data.rsi < 30) {
    rsiStatus.textContent = "Oversold";
    rsiStatus.style.color = "var(--neon-green)";
  } else if (data.rsi > 70) {
    rsiStatus.textContent = "Overbought";
    rsiStatus.style.color = "var(--magenta)";
  } else {
    rsiStatus.textContent = "Neutral";
    rsiStatus.style.color = "var(--purple-vibrant)";
  }

  // Stochastic Oscillator
  if (data.stoch_k !== undefined && data.stoch_d !== undefined) {
    stochValue.textContent = `${data.stoch_k.toFixed(1)} / ${data.stoch_d.toFixed(1)}`;
    if (data.stoch_k > data.stoch_d && data.stoch_k < 80) {
      stochStatus.textContent = "Bullish Cross";
      stochStatus.style.color = "var(--neon-green)";
    } else if (data.stoch_k < data.stoch_d && data.stoch_k > 20) {
      stochStatus.textContent = "Bearish Cross";
      stochStatus.style.color = "var(--magenta)";
    } else {
      stochStatus.textContent = "Neutral";
      stochStatus.style.color = "var(--purple-vibrant)";
    }
  }

  // Pivot Point Ladder
  pivotPoint.textContent = `${cs}${formatNumber(data.pivot || data.current_price)}`;
  resistanceR1.textContent = `${cs}${formatNumber(data.resistance_r1)}`;
  resistanceR2.textContent = `${cs}${formatNumber(data.resistance_r2 || (data.resistance_r1 * 1.02))}`;
  supportS1.textContent = `${cs}${formatNumber(data.support_s1)}`;
  supportS2.textContent = `${cs}${formatNumber(data.support_s2 || (data.support_s1 * 0.98))}`;

  swingLow20d.textContent = `${cs}${formatNumber(data.swing_low_20d)}`;
  swingHigh20d.textContent = `${cs}${formatNumber(data.swing_high_20d)}`;

  // Extended Oscillators: ADX, CCI, Williams %R, ROC 10D, OBV
  const adxEl = document.getElementById("adxValue");
  const adxSt = document.getElementById("adxStatus");
  if (adxEl && data.adx !== undefined) {
    adxEl.textContent = Number(data.adx).toFixed(1);
    if (adxSt) {
      adxSt.textContent = data.adx >= 40 ? "Strong" : data.adx >= 25 ? "Trending" : "Ranging";
      adxSt.style.color = data.adx >= 25 ? "var(--neon-green)" : "var(--text-muted)";
    }
  }
  const cciEl = document.getElementById("cciValue");
  const cciSt = document.getElementById("cciStatus");
  if (cciEl && data.cci !== undefined) {
    cciEl.textContent = Number(data.cci).toFixed(1);
    if (cciSt) {
      cciSt.textContent = data.cci > 100 ? "Bullish" : data.cci < -100 ? "Oversold" : "Neutral";
      cciSt.style.color = data.cci > 100 ? "var(--neon-green)" : data.cci < -100 ? "var(--magenta)" : "var(--text-muted)";
    }
  }
  const wrEl = document.getElementById("williamsRValue");
  const wrSt = document.getElementById("williamsRStatus");
  if (wrEl && data.williams_r !== undefined) {
    wrEl.textContent = Number(data.williams_r).toFixed(1);
    if (wrSt) {
      wrSt.textContent = data.williams_r > -20 ? "Overbought" : data.williams_r < -80 ? "Oversold" : "Neutral";
      wrSt.style.color = data.williams_r < -80 ? "var(--neon-green)" : data.williams_r > -20 ? "var(--magenta)" : "var(--text-muted)";
    }
  }
  const rocEl = document.getElementById("roc10Value");
  const obvEl = document.getElementById("obvTrendValue");
  if (rocEl && data.roc_10 !== undefined) {
    const r = Number(data.roc_10);
    rocEl.textContent = `${r >= 0 ? "+" : ""}${r.toFixed(2)}%`;
    rocEl.style.color = r >= 0 ? "var(--neon-green)" : "var(--magenta)";
  }
  if (obvEl && data.obv_trend) {
    obvEl.textContent = `OBV: ${data.obv_trend}`;
  }

  // Render Multi-Timeframe Chart
  if (fullChartData) {
    renderFilteredChart(fullChartData, cs, currentTimeframe);
  }

  // Render Walk-Forward Model vs Actual Backtest Chart
  if (data.backtest_series && data.backtest_series.dates && data.backtest_series.dates.length) {
    backtestChartInstance = renderBacktestChart(
      "backtestChart",
      backtestChartInstance,
      data.backtest_series,
      (val) => `${cs}${formatNumber(val)}`
    );
  }

  updateSaveWatchlistBtn();
}

function stopLiveTicks(scope) {
  if (liveTickTimers[scope]) {
    clearInterval(liveTickTimers[scope]);
    liveTickTimers[scope] = null;
  }
}

async function switchChartInterval(scope, interval) {
  stopLiveTicks(scope);
  currentInterval[scope] = interval;
  const hintEl = document.getElementById(scope === "equity" ? "equityToolHint" : "cryptoToolHint");

  if (scope === "equity") {
    if (!activeStockData) return;
    const cs = activeStockData.currency_sym || "$";
    if (interval === "1d") {
      fullChartData = activeStockData.chart_data;
      renderFilteredChart(fullChartData, cs, currentTimeframe);
      if (hintEl) hintEl.textContent = "Switched to 1D daily chart.";
      return;
    }
    if (interval === "1s" || interval === "2s") {
      startLiveTickStream("equity", activeStockData.ticker, interval === "1s" ? 1000 : 2000, cs);
      return;
    }
    if (hintEl) hintEl.textContent = `Loading ${interval} candles for ${activeStockData.ticker}...`;
    try {
      const res = await fetch(`/api/ohlc?ticker=${encodeURIComponent(activeStockData.ticker)}&interval=${encodeURIComponent(interval)}`);
      const data = await res.json();
      if (!res.ok || !data.success) throw new Error(data.detail || `No ${interval} data`);
      fullChartData = {
        dates: data.dates,
        opens: data.opens,
        highs: data.highs,
        lows: data.lows,
        prices: data.prices,
        sma20: data.sma20,
        sma50: data.sma50,
        volume: data.volume,
        next_date: "Next",
        predicted_price: null,
      };
      renderFilteredChart(fullChartData, cs, "ALL");
      if (hintEl) hintEl.textContent = `Showing ${data.dates.length} bars (${interval} interval).`;
    } catch (err) {
      if (hintEl) hintEl.textContent = err.message || `Failed to load ${interval} candles.`;
    }
    return;
  }

  // Crypto scope
  if (!activeCryptoData) return;
  if (interval === "1d") {
    renderCryptoChart(activeCryptoData);
    if (hintEl) hintEl.textContent = "Switched to 1D daily crypto chart.";
    return;
  }
  if (interval === "1s" || interval === "2s") {
    startLiveTickStream("crypto", activeCryptoData.symbol, interval === "1s" ? 1000 : 2000, "$");
    return;
  }
  if (hintEl) hintEl.textContent = `Loading ${interval} candles for ${activeCryptoData.symbol}...`;
  try {
    const res = await fetch(`/api/ohlc?ticker=${encodeURIComponent(activeCryptoData.symbol)}&interval=${encodeURIComponent(interval)}`);
    const data = await res.json();
    if (!res.ok || !data.success) throw new Error(data.detail || `No ${interval} data`);
    const syntheticCrypto = {
      ...activeCryptoData,
      history: data.dates.map((dt, idx) => ({
        date: dt,
        open: data.opens[idx],
        high: data.highs[idx],
        low: data.lows[idx],
        close: data.prices[idx],
        sma20: data.sma20[idx],
        sma50: data.sma50[idx],
        volume: data.volume[idx],
      })),
      forecast: [],
    };
    renderCryptoChart(syntheticCrypto);
    if (hintEl) hintEl.textContent = `Showing ${data.dates.length} bars (${interval} interval).`;
  } catch (err) {
    if (hintEl) hintEl.textContent = err.message || `Failed to load ${interval} candles.`;
  }
}

function startLiveTickStream(scope, ticker, ms, currencySym) {
  stopLiveTicks(scope);
  const hintEl = document.getElementById(scope === "equity" ? "equityToolHint" : "cryptoToolHint");
  const basePrice = scope === "equity" ? activeStockData.current_price : activeCryptoData.last_price;
  const nowStr = () => new Date().toTimeString().slice(0, 8);

  const ticks = [{
    date: nowStr(),
    o: basePrice,
    h: basePrice,
    l: basePrice,
    c: basePrice,
  }];

  const renderLive = () => {
    const labels = ticks.map((t) => t.date);
    const closes = ticks.map((t) => t.c);
    const ohlc = ticks.map((t) => ({ o: t.o, h: t.h, l: t.l, c: t.c }));
    chartToolsState[scope].ohlc = ohlc;
    const emptyPad = new Array(ticks.length).fill(null);
    if (scope === "equity") {
      renderChart(labels, closes, emptyPad, emptyPad, emptyPad, emptyPad, currencySym);
    } else {
      renderCryptoChart({
        ...activeCryptoData,
        history: ticks.map((t) => ({ date: t.date, open: t.o, high: t.h, low: t.l, close: t.c, sma20: null, sma50: null, volume: 0 })),
        forecast: [],
      });
    }
  };

  renderLive();
  if (hintEl) hintEl.textContent = `Live ${ms / 1000}s tick stream started for ${ticker}...`;

  let inFlight = false;
  liveTickTimers[scope] = setInterval(async () => {
    if (inFlight) return;
    inFlight = true;
    try {
      const res = await fetch(`/api/tick?ticker=${encodeURIComponent(ticker)}`);
      if (res.ok) {
        const d = await res.json();
        if (d && typeof d.price === "number") {
          const prevC = ticks[ticks.length - 1].c;
          const bar = {
            date: nowStr(),
            o: prevC,
            h: Math.max(prevC, d.price),
            l: Math.min(prevC, d.price),
            c: d.price,
          };
          ticks.push(bar);
          if (ticks.length > 60) ticks.shift();
          renderLive();
          if (hintEl) {
            const fmt = scope === "crypto" ? formatCryptoPrice(d.price) : `${currencySym}${formatNumber(d.price)}`;
            hintEl.textContent = `Live ${ms / 1000}s stream • ${ticker}: ${fmt} (${bar.date})`;
          }
        }
      }
    } catch (_) {
      // Ignore transient tick errors
    } finally {
      inFlight = false;
    }
  }, ms);
}

/**
 * Filter Chart Data by Timeframe and Render
 */
function renderFilteredChart(chartData, currencySym, timeframe) {
  let sliceCount = 126; // default 6M
  if (timeframe === "1M") sliceCount = 21;
  else if (timeframe === "3M") sliceCount = 63;
  else if (timeframe === "6M") sliceCount = 126;
  else if (timeframe === "1Y") sliceCount = 252;
  else if (timeframe === "ALL") sliceCount = chartData.dates.length;

  const totalLen = chartData.dates.length;
  const startIdx = Math.max(0, totalLen - sliceCount);

  const dates = [...chartData.dates.slice(startIdx), chartData.next_date];
  const histPrices = [...chartData.prices.slice(startIdx), null];
  const sma20 = [...chartData.sma20.slice(startIdx), null];
  const sma50 = [...chartData.sma50.slice(startIdx), null];
  const volume = [...chartData.volume.slice(startIdx), null];

  // Target Point Projection
  const targetData = new Array(dates.length).fill(null);
  targetData[dates.length - 2] = chartData.prices[totalLen - 1]; // Anchor to last close
  targetData[dates.length - 1] = chartData.predicted_price; // Next close projection

  const opens = chartData.opens ? chartData.opens.slice(startIdx) : chartData.prices.slice(startIdx);
  const highs = chartData.highs ? chartData.highs.slice(startIdx) : chartData.prices.slice(startIdx);
  const lows = chartData.lows ? chartData.lows.slice(startIdx) : chartData.prices.slice(startIdx);
  const closes = chartData.prices.slice(startIdx);
  const ohlc = closes.map((c, i) => ({
    o: opens[i] ?? c,
    h: highs[i] ?? c,
    l: lows[i] ?? c,
    c,
  }));
  ohlc.push(null);
  chartToolsState.equity.ohlc = ohlc;

  renderChart(dates, histPrices, sma20, sma50, targetData, volume, currencySym);
}

/**
 * Render Chart.js Chart (Pure White & Amethyst Edition)
 */
function renderChart(dates, histPrices, sma20, sma50, targetData, volume, currencySym) {
  const canvas = document.getElementById("priceChart");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");

  if (priceChartInstance) {
    priceChartInstance.destroy();
  }

  const c = getChartColors();
  const ind = chartToolsState.equity.indicators;
  const ema12 = ind.ema12 ? computeEMA(histPrices, 12) : [];
  const ema26 = ind.ema26 ? computeEMA(histPrices, 26) : [];
  const vwap20 = ind.vwap ? computeVWAP(histPrices, volume, 20) : [];
  const bb = ind.bb ? computeBollinger(histPrices, 20, 2) : null;
  const donchian = ind.donchian ? computeDonchian(histPrices, 20) : null;

  // Volume Bar Colors: Green for up sessions, Magenta for down sessions
  const volumeColors = [];
  for (let i = 0; i < histPrices.length - 1; i++) {
    if (i === 0 || histPrices[i] >= histPrices[i - 1]) {
      volumeColors.push("rgba(16, 185, 129, 0.3)");
    } else {
      volumeColors.push("rgba(244, 63, 94, 0.3)");
    }
  }
  volumeColors.push("rgba(124, 58, 237, 0.35)");

  const datasets = [
    {
      type: "line",
      label: "Close Price",
      data: histPrices,
      borderColor: ind.candles ? "transparent" : c.actual,
      backgroundColor: ind.candles ? "transparent" : "rgba(21, 128, 61, 0.06)",
      borderWidth: ind.candles ? 0 : 2,
      fill: !ind.candles,
      tension: 0.1,
      pointRadius: 0,
      pointHoverRadius: ind.candles ? 0 : 5,
      pointHoverBackgroundColor: c.actual,
      pointHoverBorderColor: "#ffffff",
      yAxisID: "y",
    },
    {
      type: "line",
      label: "Model Target",
      data: targetData,
      borderColor: "#0284c7",
      borderWidth: 2.2,
      borderDash: [3, 3],
      fill: false,
      pointRadius: (ctx) => (ctx.dataIndex === dates.length - 1 ? 7 : 0),
      pointBackgroundColor: "#059669",
      pointBorderColor: "#ffffff",
      pointBorderWidth: 2.5,
      yAxisID: "y",
    },
    {
      type: "bar",
      label: "Volume",
      data: volume,
      backgroundColor: volumeColors,
      borderWidth: 0,
      yAxisID: "yVolume",
      barPercentage: 0.6,
    }
  ];

  if (ind.sma20) {
    datasets.push({
      type: "line", label: "SMA 20", data: sma20, borderColor: c.tickX,
      borderWidth: 1.4, borderDash: [4, 4], fill: false, pointRadius: 0, tension: 0.1, yAxisID: "y",
    });
  }
  if (ind.sma50) {
    datasets.push({
      type: "line", label: "SMA 50", data: sma50, borderColor: "#2563eb",
      borderWidth: 1.5, borderDash: [6, 4], fill: false, pointRadius: 0, tension: 0.1, yAxisID: "y",
    });
  }
  if (ind.ema12) {
    datasets.push({
      type: "line", label: "EMA 12", data: ema12, borderColor: "#d97706",
      borderWidth: 1.4, fill: false, pointRadius: 0, tension: 0.1, yAxisID: "y",
    });
  }
  if (ind.ema26) {
    datasets.push({
      type: "line", label: "EMA 26", data: ema26, borderColor: "#9333ea",
      borderWidth: 1.4, fill: false, pointRadius: 0, tension: 0.1, yAxisID: "y",
    });
  }
  if (ind.vwap) {
    datasets.push({
      type: "line", label: "VWAP (20D)", data: vwap20, borderColor: "#0d9488",
      borderWidth: 1.5, borderDash: [3, 2], fill: false, pointRadius: 0, tension: 0.1, yAxisID: "y",
    });
  }
  if (ind.donchian && donchian) {
    datasets.push(
      {
        type: "line", label: "Donchian High (20D)", data: donchian.upper, borderColor: "rgba(217, 119, 6, 0.55)",
        borderWidth: 1.1, borderDash: [4, 3], fill: false, pointRadius: 0, yAxisID: "y",
      },
      {
        type: "line", label: "Donchian Low (20D)", data: donchian.lower, borderColor: "rgba(217, 119, 6, 0.55)",
        borderWidth: 1.1, borderDash: [4, 3], fill: false, pointRadius: 0, yAxisID: "y",
      }
    );
  }
  if (ind.bb && bb) {
    datasets.push(
      {
        type: "line", label: "BB Upper (20,2)", data: bb.upper, borderColor: "rgba(3, 105, 161, 0.55)",
        backgroundColor: "rgba(3, 105, 161, 0.05)", borderWidth: 1, borderDash: [2, 2], fill: "+1", pointRadius: 0, tension: 0.1, yAxisID: "y",
      },
      {
        type: "line", label: "BB Lower (20,2)", data: bb.lower, borderColor: "rgba(3, 105, 161, 0.55)",
        borderWidth: 1, borderDash: [2, 2], fill: false, pointRadius: 0, tension: 0.1, yAxisID: "y",
      }
    );
  }
  if (ind.pivots && activeStockData) {
    const r1Arr = new Array(dates.length).fill(activeStockData.resistance_r1);
    const s1Arr = new Array(dates.length).fill(activeStockData.support_s1);
    datasets.push(
      {
        type: "line", label: "Resistance R1", data: r1Arr, borderColor: "rgba(185, 28, 28, 0.55)",
        borderWidth: 1.2, borderDash: [4, 4], fill: false, pointRadius: 0, yAxisID: "y",
      },
      {
        type: "line", label: "Support S1", data: s1Arr, borderColor: "rgba(21, 128, 61, 0.55)",
        borderWidth: 1.2, borderDash: [4, 4], fill: false, pointRadius: 0, yAxisID: "y",
      }
    );
  }

  priceChartInstance = new Chart(ctx, {
    data: { labels: dates, datasets },
    plugins: [
      createCandlestickPlugin("equity"),
      createDrawingsPlugin("equity", () => (activeStockData ? activeStockData.ticker : "EQUITY"), (v) => `${currencySym}${formatNumber(v)}`),
    ],
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: {
        mode: "index",
        intersect: false,
      },
      plugins: {
        legend: { display: false },
        tooltip: {
          enabled: chartToolsState.equity.activeTool === "pointer",
          backgroundColor: "rgba(15, 23, 42, 0.95)",
          titleColor: "#ffffff",
          bodyColor: "#f1f5f9",
          borderColor: "rgba(124, 58, 237, 0.4)",
          borderWidth: 1,
          padding: 12,
          titleFont: { family: "'Plus Jakarta Sans', sans-serif", size: 12, weight: "bold" },
          bodyFont: { family: "'JetBrains Mono', monospace", size: 12 },
          callbacks: {
            label: function (context) {
              const val = context.raw;
              if (val === null || val === undefined) return null;
              if (context.dataset.label === "Volume") {
                return `Volume: ${Number(val).toLocaleString()}`;
              }
              if (context.dataset.label === "Close Price" && chartToolsState.equity.indicators.candles) {
                const bar = chartToolsState.equity.ohlc && chartToolsState.equity.ohlc[context.dataIndex];
                if (bar) {
                  return `O:${currencySym}${formatNumber(bar.o)}  H:${currencySym}${formatNumber(bar.h)}  L:${currencySym}${formatNumber(bar.l)}  C:${currencySym}${formatNumber(bar.c)}`;
                }
              }
              return `${context.dataset.label}: ${currencySym}${formatNumber(val)}`;
            },
            afterBody: function (items) {
              if (!chartToolsState.equity.indicators.patterns || !items.length) return [];
              const idx = items[0].dataIndex;
              const p = (chartToolsState.equity.patterns || []).find((m) => m.index === idx);
              return p ? [`Pattern: ${p.name} (${p.bias.toUpperCase()})`] : [];
            }
          }
        }
      },
      scales: {
        x: {
          grid: { color: c.grid },
          ticks: { color: c.tickX, font: { size: 11, family: "'JetBrains Mono', monospace" }, maxTicksLimit: 8 }
        },
        y: {
          position: "right",
          grid: { color: c.grid },
          ticks: {
            color: c.tickY,
            font: { size: 11, family: "'JetBrains Mono', monospace" },
            callback: (val) => `${currencySym}${formatNumber(val)}`
          }
        },
        yVolume: {
          position: "left",
          display: false,
          max: (ctx) => {
            const vals = volume.filter((v) => v !== null && !isNaN(v));
            return vals.length ? Math.max(...vals) * 4 : 1000;
          }
        }
      }
    }
  });
}

/**
 * Analyst Chat Interaction
 */
async function sendMessage(msg) {
  const trimmed = msg.trim().slice(0, 500);
  if (!trimmed) return;
  appendChatMessage(trimmed, "user");
  const tempMsgId = appendChatMessage("Reviewing quantitative matrices and order levels...", "assistant", true);

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: trimmed,
        ticker: activeStockData ? activeStockData.ticker : null
      })
    });
    const data = await res.json();
    if (!res.ok) {
      updateChatMessage(tempMsgId, data.detail || "Request rejected by server.");
      return;
    }
    updateChatMessage(tempMsgId, data.reply || "No response received.");
  } catch (err) {
    updateChatMessage(tempMsgId, "Unable to connect to the quantitative analyst service.");
  }
}

function appendChatMessage(text, role, isPending = false) {
  const id = "msg-" + Date.now() + Math.random().toString(36).substring(2, 6);
  const wrapper = document.createElement("div");
  wrapper.className = `chat-message ${role}`;

  const bubble = document.createElement("div");
  bubble.className = "chat-bubble";
  bubble.id = id;

  if (role === "user") {
    bubble.innerHTML = escapeHtml(text);
  } else {
    bubble.innerHTML = `
      <span class="chat-sender">Market Desk Analyst</span>
      ${isPending ? `<i class="fa-solid fa-spinner fa-spin" style="color: var(--neon-green); margin-right: 6px;"></i> ${escapeHtml(text)}` : formatMarkdown(text)}
    `;
  }

  wrapper.appendChild(bubble);
  chatHistory.appendChild(wrapper);
  chatHistory.scrollTop = chatHistory.scrollHeight;
  return id;
}

function updateChatMessage(id, newText) {
  const el = document.getElementById(id);
  if (el) {
    el.innerHTML = `
      <span class="chat-sender">Market Desk Analyst</span>
      ${formatMarkdown(newText)}
    `;
    chatHistory.scrollTop = chatHistory.scrollHeight;
  }
}

/**
 * Loading & Error Helpers
 */
function showLoading() {
  loadingState.style.display = "flex";
  resultsSection.style.display = "none";
  submitBtn.disabled = true;
  submitBtn.style.opacity = "0.6";
}

function hideLoading() {
  loadingState.style.display = "none";
  submitBtn.disabled = false;
  submitBtn.style.opacity = "1";
}

function showError(msg) {
  errorMessage.textContent = msg;
  errorBanner.style.display = "flex";
}

function hideError() {
  errorBanner.style.display = "none";
}

/**
 * Format Helpers
 */
function formatNumber(num) {
  if (num === null || num === undefined || isNaN(num)) return "0.00";
  return Number(num).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function formatMarketCap(mcap, currencyCode) {
  if (!mcap || isNaN(mcap)) return "N/A";
  const num = Number(mcap);
  if (currencyCode === "INR") {
    if (num >= 1e12) return `₹${(num / 1e12).toFixed(2)} Lakh Cr`;
    if (num >= 1e7) return `₹${(num / 1e7).toFixed(2)} Cr`;
    return `₹${num.toLocaleString()}`;
  } else {
    if (num >= 1e12) return `$${(num / 1e12).toFixed(2)}T`;
    if (num >= 1e9) return `$${(num / 1e9).toFixed(2)}B`;
    if (num >= 1e6) return `$${(num / 1e6).toFixed(2)}M`;
    return `$${num.toLocaleString()}`;
  }
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.innerText = text;
  return div.innerHTML;
}

function updateSeoMeta(title, description) {
  document.title = title;
  const descTag = document.querySelector('meta[name="description"]');
  if (descTag) descTag.setAttribute("content", description);
  const ogTitle = document.querySelector('meta[property="og:title"]');
  if (ogTitle) ogTitle.setAttribute("content", title);
  const ogDesc = document.querySelector('meta[property="og:description"]');
  if (ogDesc) ogDesc.setAttribute("content", description);
}

function formatMarkdown(text) {
  return escapeHtml(String(text || ""))
    .replace(/\*\*(.*?)\*\*/g, "<b>$1</b>")
    .replace(/\*(.*?)\*/g, "<i>$1</i>")
    .replace(/\n/g, "<br>");
}

/* ==========================================================================
   Mode Switcher & Crypto Charts Integration
   ========================================================================== */

function setupModeSwitcher() {
  const modeBtns = document.querySelectorAll(".mode-btn");
  const equitiesView = document.getElementById("equitiesView");
  const cryptoView = document.getElementById("cryptoView");
  const paperView = document.getElementById("paperView");

  modeBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      modeBtns.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");

      const mode = btn.getAttribute("data-mode");
      equitiesView.classList.toggle("active", mode === "equities");
      cryptoView.classList.toggle("active", mode === "crypto");
      if (paperView) paperView.classList.toggle("active", mode === "paper");

      if (mode === "crypto") {
        if (!cryptoLoadedOnce) {
          cryptoLoadedOnce = true;
          analyzeCrypto(cryptoInput.value.trim() || "BTC", cryptoDays.value);
        } else {
          if (cryptoChartInstance) cryptoChartInstance.resize();
          if (cryptoBacktestChartInstance) cryptoBacktestChartInstance.resize();
        }
      } else if (mode === "equities") {
        if (priceChartInstance) {
          priceChartInstance.resize();
        }
      } else if (mode === "paper") {
        const symInput = document.getElementById("paperSymbolInput");
        if (symInput && !symInput.value.trim()) {
          const defaultSym = (activeStockData && activeStockData.ticker) || (activeCryptoData && activeCryptoData.symbol) || "AAPL";
          symInput.value = defaultSym;
        }
        renderPaperPortfolio();
      }
    });
  });
}

function setupCryptoListeners() {
  if (!cryptoForm) return;

  cryptoForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const sym = cryptoInput.value.trim() || "BTC";
    analyzeCrypto(sym, cryptoDays.value);
  });

  cryptoDays.addEventListener("change", () => {
    const sym = cryptoInput.value.trim() || "BTC";
    analyzeCrypto(sym, cryptoDays.value);
  });

  document.querySelectorAll(".crypto-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.querySelectorAll(".crypto-chip").forEach((c) => c.classList.remove("active"));
      chip.classList.add("active");
      const coin = chip.getAttribute("data-coin");
      cryptoInput.value = coin;
      analyzeCrypto(coin, cryptoDays.value);
    });
  });
}

async function analyzeCrypto(symbol, days = 7) {
  stopLiveTicks("crypto");
  currentInterval.crypto = "1d";
  const crSelReset = document.getElementById("cryptoIntervalSelect");
  if (crSelReset) crSelReset.value = "1d";
  lastCryptoQuery = { symbol, days };
  const reqId = ++cryptoRequestSeq;
  const cacheKey = `crypto:${(symbol || "").trim().toUpperCase()}:${days}`;
  const cached = getClientCache(cacheKey);

  cryptoErrorBanner.style.display = "none";
  if (cached) {
    document.querySelectorAll(".crypto-chip").forEach((chip) => {
      chip.classList.toggle("active", (chip.getAttribute("data-coin") || "").toUpperCase() === (cached.data.base_symbol || "").toUpperCase());
    });
    renderCryptoData(cached.data, days);
    cryptoLoadingState.style.display = "none";
    cryptoResults.style.display = "flex";
    if (cached.ageMs < CLIENT_CACHE_FRESH_MS) return;
  } else {
    cryptoLoadingState.style.display = "flex";
    cryptoResults.style.display = "none";
    cryptoPredictBtn.disabled = true;
    cryptoPredictBtn.style.opacity = "0.6";
  }

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 25000);

  try {
    const res = await fetch(`/api/crypto/${encodeURIComponent(symbol)}?days=${encodeURIComponent(days)}`, { signal: controller.signal });
    clearTimeout(timeoutId);
    const data = await res.json();
    if (reqId !== cryptoRequestSeq) return; // Ignore stale out-of-order response
    if (!res.ok) {
      throw new Error(data.detail || `Unable to load crypto data for "${symbol}".`);
    }

    setClientCache(cacheKey, data);
    document.querySelectorAll(".crypto-chip").forEach((chip) => {
      chip.classList.toggle("active", (chip.getAttribute("data-coin") || "").toUpperCase() === (data.base_symbol || "").toUpperCase());
    });

    renderCryptoData(data, days);
    cryptoResults.style.display = "flex";
  } catch (err) {
    clearTimeout(timeoutId);
    if (reqId !== cryptoRequestSeq) return;
    if (!cached) {
      cryptoErrorMessage.textContent = err.name === "AbortError"
        ? "Crypto forecast timed out. Click Retry to try again."
        : (err.message || "Network error while fetching crypto forecast.");
      cryptoErrorBanner.style.display = "flex";
    }
  } finally {
    if (reqId === cryptoRequestSeq) {
      cryptoLoadingState.style.display = "none";
      cryptoPredictBtn.disabled = false;
      cryptoPredictBtn.style.opacity = "1";
    }
  }
}

function formatCryptoPrice(n) {
  const num = Number(n);
  if (isNaN(num)) return "$0.00";
  return "$" + num.toLocaleString(undefined, {
    minimumFractionDigits: num < 1 ? 4 : 2,
    maximumFractionDigits: num < 1 ? 6 : 2,
  });
}

function renderCryptoData(d, days) {
  activeCryptoData = d;
  const pctClass = d.predicted_change_pct > 0.5 ? "val-up" : d.predicted_change_pct < -0.5 ? "val-down" : "val-flat";
  const sign = d.predicted_change_pct > 0 ? "+" : "";

  document.getElementById("cryptoTitle").textContent = `${d.name || d.symbol} (${d.symbol})`;
  document.getElementById("cryptoLastPrice").textContent = formatCryptoPrice(d.last_price);

  updateSeoMeta(
    `${d.name || d.symbol} (${d.symbol}) ${days}-Day Crypto Forecast & Chart — MarketPulse`,
    `${d.name || d.symbol} (${d.symbol}) price ${formatCryptoPrice(d.last_price)}, ${days}-day ML forecast ${sign}${d.predicted_change_pct.toFixed(2)}%, signal ${d.signal}, and 95% confidence bounds.`
  );

  const horizonLabel = document.getElementById("cryptoHorizonLabel");
  horizonLabel.textContent = `Predicted ${days}-Day Change`;

  const predChangeEl = document.getElementById("cryptoPredChange");
  predChangeEl.textContent = `${sign}${d.predicted_change_pct.toFixed(2)}%`;
  predChangeEl.className = `metric-tile-value ${pctClass}`;

  document.getElementById("cryptoDirAcc").textContent = `${d.backtest_direction_accuracy_pct}%`;
  document.getElementById("cryptoAlwaysUpText").textContent = `${d.always_up_baseline_pct !== undefined ? d.always_up_baseline_pct : "--"}%`;
  document.getElementById("cryptoNTestLabel").textContent = `Walk-forward OOS (n=${d.n_test || "--"} days)`;
  document.getElementById("cryptoMaeModel").textContent = `${d.mae_model_pct !== undefined ? d.mae_model_pct : "--"}%`;
  document.getElementById("cryptoMaeBaseline").textContent = `${d.mae_no_change_pct !== undefined ? d.mae_no_change_pct : "--"}%`;
  document.getElementById("cryptoMape").textContent = `1-Day MAPE: ${d.backtest_1d_mape_pct}% vs ${d.mape_no_change_pct !== undefined ? d.mape_no_change_pct : "--"}%`;
  document.getElementById("cryptoDisclaimer").textContent = d.disclaimer || "";

  const cBadge = document.getElementById("cryptoBaselineBadge");
  if (cBadge) {
    if (d.beats_baseline) {
      cBadge.textContent = `Beats Baselines (n=${d.n_test || 0})`;
      cBadge.style.color = "var(--neon-green)";
      cBadge.style.borderColor = "var(--neon-green-border)";
      cBadge.style.backgroundColor = "var(--neon-green-bg)";
    } else {
      cBadge.textContent = `Does Not Beat Baseline (n=${d.n_test || 0}) · Signal Neutralized`;
      cBadge.style.color = "var(--magenta)";
      cBadge.style.borderColor = "var(--magenta-border)";
      cBadge.style.backgroundColor = "var(--magenta-bg)";
    }
  }

  const signalPill = document.getElementById("cryptoSignalPill");
  document.getElementById("cryptoSignalText").textContent = d.signal;
  signalPill.className = "signal-pill";
  if (d.signal.includes("SELL")) signalPill.classList.add("bearish");
  else if (d.signal.includes("HOLD") || d.signal.includes("NEUTRAL")) signalPill.classList.add("neutral");

  // Render Forecast Table
  const tbody = document.getElementById("cryptoForecastBody");
  tbody.innerHTML = "";
  d.forecast.forEach((f) => {
    const chg = ((f.price / d.last_price) - 1) * 100;
    const chgCls = chg > 0.5 ? "up" : chg < -0.5 ? "down" : "flat";
    const chgStr = `${chg > 0 ? "+" : ""}${chg.toFixed(2)}%`;

    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${escapeHtml(f.date)}</td>
      <td>${formatCryptoPrice(f.price)}</td>
      <td>${formatCryptoPrice(f.low)}</td>
      <td>${formatCryptoPrice(f.high)}</td>
      <td class="${chgCls}">${chgStr}</td>
    `;
    tbody.appendChild(tr);
  });

  renderCryptoChart(d);

  if (d.backtest_series && d.backtest_series.dates && d.backtest_series.dates.length) {
    cryptoBacktestChartInstance = renderBacktestChart(
      "cryptoBacktestChart",
      cryptoBacktestChartInstance,
      d.backtest_series,
      (val) => formatCryptoPrice(val)
    );
  }
  updateSaveCryptoWatchlistBtn();
}

function renderCryptoChart(d) {
  const canvas = document.getElementById("cryptoChart");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");

  if (cryptoChartInstance) {
    cryptoChartInstance.destroy();
  }

  const c = getChartColors();

  // Volume Bar Colors: Green for up sessions, Magenta for down sessions

  const H = d.history.length;
  const F = d.forecast.length;
  const pad = (n) => new Array(n).fill(null);
  const lastClose = d.history[H - 1].close;

  const labels = [...d.history.map((p) => p.date), ...d.forecast.map((p) => p.date)];
  const histClose = [...d.history.map((p) => p.close), ...pad(F)];
  const sma20 = [...d.history.map((p) => p.sma20), ...pad(F)];
  const sma50 = [...d.history.map((p) => p.sma50), ...pad(F)];
  const volume = [...d.history.map((p) => p.volume), ...pad(F)];

  const fcLine = [...pad(H - 1), lastClose, ...d.forecast.map((p) => p.price)];
  const upperBand = [...pad(H - 1), lastClose, ...d.forecast.map((p) => p.high)];
  const lowerBand = [...pad(H - 1), lastClose, ...d.forecast.map((p) => p.low)];

  const ind = chartToolsState.crypto.indicators;
  const ohlc = d.history.map((p) => ({
    o: p.open ?? p.close,
    h: p.high ?? p.close,
    l: p.low ?? p.close,
    c: p.close,
  })).concat(pad(F).map(() => null));
  chartToolsState.crypto.ohlc = ohlc;

  const ema12 = ind.ema12 ? computeEMA(histClose, 12) : [];
  const ema26 = ind.ema26 ? computeEMA(histClose, 26) : [];
  const vwap20 = ind.vwap ? computeVWAP(histClose, volume, 20) : [];
  const bb = ind.bb ? computeBollinger(histClose, 20, 2) : null;
  const donchian = ind.donchian ? computeDonchian(histClose, 20) : null;

  const volColors = d.history.map((p, i) =>
    i === 0 || p.close >= d.history[i - 1].close ? "rgba(16, 185, 129, 0.25)" : "rgba(244, 63, 94, 0.25)"
  ).concat(pad(F).map(() => "rgba(124, 58, 237, 0.2)"));

  const datasets = [
    {
      type: "line", label: "Close Price", data: histClose,
      borderColor: ind.candles ? "transparent" : c.actual,
      backgroundColor: ind.candles ? "transparent" : "rgba(21, 128, 61, 0.06)",
      borderWidth: ind.candles ? 0 : 2, fill: !ind.candles,
      tension: 0.15, pointRadius: 0, pointHoverRadius: ind.candles ? 0 : 5, yAxisID: "y",
    },
    {
      type: "line", label: "95% Upper Bound", data: upperBand, borderColor: "rgba(124, 58, 237, 0.35)",
      backgroundColor: "rgba(124, 58, 237, 0.08)", borderWidth: 1, fill: "+1",
      pointRadius: 0, tension: 0.2, yAxisID: "y",
    },
    {
      type: "line", label: "95% Lower Bound", data: lowerBand, borderColor: "rgba(124, 58, 237, 0.35)",
      borderWidth: 1, fill: false, pointRadius: 0, tension: 0.2, yAxisID: "y",
    },
    {
      type: "line", label: "Forecast Target", data: fcLine, borderColor: "#7c3aed",
      borderWidth: 2.5, borderDash: [5, 4], fill: false,
      pointRadius: (ctx) => (ctx.dataIndex >= H ? 4 : 0), pointBackgroundColor: "#059669",
      pointBorderColor: "#ffffff", pointBorderWidth: 1.5, tension: 0.2, yAxisID: "y",
    },
    {
      type: "bar", label: "Volume", data: volume, backgroundColor: volColors,
      borderWidth: 0, yAxisID: "yVolume", barPercentage: 0.6,
    },
  ];

  if (ind.sma20) {
    datasets.push({
      type: "line", label: "SMA 20", data: sma20, borderColor: c.tickX,
      borderWidth: 1.4, borderDash: [4, 4], fill: false, pointRadius: 0, tension: 0.15, yAxisID: "y",
    });
  }
  if (ind.sma50) {
    datasets.push({
      type: "line", label: "SMA 50", data: sma50, borderColor: "#2563eb",
      borderWidth: 1.4, borderDash: [6, 4], fill: false, pointRadius: 0, tension: 0.15, yAxisID: "y",
    });
  }
  if (ind.ema12) {
    datasets.push({
      type: "line", label: "EMA 12", data: ema12, borderColor: "#d97706",
      borderWidth: 1.4, fill: false, pointRadius: 0, tension: 0.15, yAxisID: "y",
    });
  }
  if (ind.ema26) {
    datasets.push({
      type: "line", label: "EMA 26", data: ema26, borderColor: "#9333ea",
      borderWidth: 1.4, fill: false, pointRadius: 0, tension: 0.15, yAxisID: "y",
    });
  }
  if (ind.vwap) {
    datasets.push({
      type: "line", label: "VWAP (20D)", data: vwap20, borderColor: "#0d9488",
      borderWidth: 1.5, borderDash: [3, 2], fill: false, pointRadius: 0, tension: 0.15, yAxisID: "y",
    });
  }
  if (ind.donchian && donchian) {
    datasets.push(
      {
        type: "line", label: "Donchian High (20D)", data: donchian.upper, borderColor: "rgba(217, 119, 6, 0.55)",
        borderWidth: 1.1, borderDash: [4, 3], fill: false, pointRadius: 0, yAxisID: "y",
      },
      {
        type: "line", label: "Donchian Low (20D)", data: donchian.lower, borderColor: "rgba(217, 119, 6, 0.55)",
        borderWidth: 1.1, borderDash: [4, 3], fill: false, pointRadius: 0, yAxisID: "y",
      }
    );
  }
  if (ind.bb && bb) {
    datasets.push(
      {
        type: "line", label: "BB Upper (20,2)", data: bb.upper, borderColor: "rgba(3, 105, 161, 0.55)",
        backgroundColor: "rgba(3, 105, 161, 0.05)", borderWidth: 1, borderDash: [2, 2], fill: "+1", pointRadius: 0, tension: 0.15, yAxisID: "y",
      },
      {
        type: "line", label: "BB Lower (20,2)", data: bb.lower, borderColor: "rgba(3, 105, 161, 0.55)",
        borderWidth: 1, borderDash: [2, 2], fill: false, pointRadius: 0, tension: 0.15, yAxisID: "y",
      }
    );
  }

  cryptoChartInstance = new Chart(ctx, {
    data: { labels, datasets },
    plugins: [
      createCandlestickPlugin("crypto"),
      createDrawingsPlugin("crypto", () => (activeCryptoData ? activeCryptoData.symbol : "CRYPTO"), (v) => formatCryptoPrice(v)),
    ],
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: { display: false },
        tooltip: {
          enabled: chartToolsState.crypto.activeTool === "pointer",
          backgroundColor: "rgba(15, 23, 42, 0.95)",
          titleColor: "#ffffff",
          bodyColor: "#f1f5f9",
          borderColor: "rgba(124, 58, 237, 0.4)",
          borderWidth: 1,
          padding: 12,
          titleFont: { family: "'Plus Jakarta Sans', sans-serif", size: 12, weight: "bold" },
          bodyFont: { family: "'JetBrains Mono', monospace", size: 12 },
          callbacks: {
            label: function (context) {
              const val = context.raw;
              if (val === null || val === undefined) return null;
              if (context.dataset.label === "Volume") {
                return `Volume: ${Number(val).toLocaleString()}`;
              }
              if (context.dataset.label === "Close Price" && chartToolsState.crypto.indicators.candles) {
                const bar = chartToolsState.crypto.ohlc && chartToolsState.crypto.ohlc[context.dataIndex];
                if (bar) {
                  return `O:${formatCryptoPrice(bar.o)}  H:${formatCryptoPrice(bar.h)}  L:${formatCryptoPrice(bar.l)}  C:${formatCryptoPrice(bar.c)}`;
                }
              }
              return `${context.dataset.label}: ${formatCryptoPrice(val)}`;
            },
            afterBody: function (items) {
              if (!chartToolsState.crypto.indicators.patterns || !items.length) return [];
              const idx = items[0].dataIndex;
              const p = (chartToolsState.crypto.patterns || []).find((m) => m.index === idx);
              return p ? [`Pattern: ${p.name} (${p.bias.toUpperCase()})`] : [];
            },
          },
        },
      },
      scales: {
        x: {
          grid: { color: c.grid },
          ticks: { color: c.tickX, font: { size: 11, family: "'JetBrains Mono', monospace" }, maxTicksLimit: 9 },
        },
        y: {
          position: "right",
          grid: { color: c.grid },
          ticks: {
            color: c.tickY,
            font: { size: 11, family: "'JetBrains Mono', monospace" },
            callback: (val) => formatCryptoPrice(val),
          },
        },
        yVolume: {
          position: "left",
          display: false,
          max: () => {
            const vals = volume.filter((v) => v !== null && !isNaN(v));
            return vals.length ? Math.max(...vals) * 4.5 : 1000;
          },
        },
      },
    },
  });
}

/* ==========================================================================
   Model-vs-Actual Backtest Chart, Theme Toggle, Retry & localStorage Watchlist
   ========================================================================== */

function getChartColors() {
  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
  return {
    grid: isDark ? "rgba(255, 255, 255, 0.06)" : "rgba(0, 0, 0, 0.05)",
    tickX: isDark ? "#9ca3af" : "#6b7280",
    tickY: isDark ? "#d1d5db" : "#374151",
    actual: isDark ? "#22c55e" : "#15803d",
    pred: isDark ? "#94a3b8" : "#0f172a",
  };
}

function renderBacktestChart(canvasId, prevInstance, series, formatFn) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return prevInstance;
  if (prevInstance) prevInstance.destroy();

  const c = getChartColors();
  return new Chart(canvas.getContext("2d"), {
    type: "line",
    data: {
      labels: series.dates,
      datasets: [
        {
          label: "Actual Close",
          data: series.actual,
          borderColor: c.actual,
          borderWidth: 2,
          pointRadius: 0,
          tension: 0.15,
          fill: false,
        },
        {
          label: "Walk-Forward Model Predicted",
          data: series.predicted,
          borderColor: c.pred,
          borderWidth: 1.8,
          borderDash: [4, 3],
          pointRadius: 0,
          tension: 0.15,
          fill: false,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: { display: false },
        tooltip: {
          enabled: chartToolsState.crypto.activeTool === "pointer",
          backgroundColor: "rgba(15, 23, 42, 0.95)",
          titleColor: "#ffffff",
          bodyColor: "#f1f5f9",
          borderColor: "rgba(124, 58, 237, 0.4)",
          borderWidth: 1,
          padding: 10,
          callbacks: {
            label: (ctx) => `${ctx.dataset.label}: ${formatFn(ctx.raw)}`,
          },
        },
      },
      scales: {
        x: {
          grid: { color: c.grid },
          ticks: { color: c.tickX, font: { size: 11, family: "'JetBrains Mono', monospace" }, maxTicksLimit: 8 },
        },
        y: {
          position: "right",
          grid: { color: c.grid },
          ticks: {
            color: c.tickY,
            font: { size: 11, family: "'JetBrains Mono', monospace" },
            callback: (val) => formatFn(val),
          },
        },
      },
    },
  });
}

function initTheme() {
  const saved = localStorage.getItem("marketpulse_theme") || "light";
  applyTheme(saved);

  const btn = document.getElementById("themeToggleBtn");
  if (btn) {
    btn.addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
      const next = current === "dark" ? "light" : "dark";
      localStorage.setItem("marketpulse_theme", next);
      applyTheme(next);
      // Re-render charts so grid/tick colors match the active theme
      if (fullChartData && activeStockData) {
        renderFilteredChart(fullChartData, activeStockData.currency_sym || "$", currentTimeframe);
        if (activeStockData.backtest_series && activeStockData.backtest_series.dates) {
          const cs = activeStockData.currency_sym || "$";
          backtestChartInstance = renderBacktestChart(
            "backtestChart",
            backtestChartInstance,
            activeStockData.backtest_series,
            (val) => `${cs}${formatNumber(val)}`
          );
        }
      }
      if (activeCryptoData) {
        renderCryptoChart(activeCryptoData);
        if (activeCryptoData.backtest_series && activeCryptoData.backtest_series.dates) {
          cryptoBacktestChartInstance = renderBacktestChart(
            "cryptoBacktestChart",
            cryptoBacktestChartInstance,
            activeCryptoData.backtest_series,
            (val) => formatCryptoPrice(val)
          );
        }
      }
    });
  }
}

function applyTheme(theme) {
  const icon = document.getElementById("themeToggleIcon");
  const text = document.getElementById("themeToggleText");
  if (theme === "dark") {
    document.documentElement.setAttribute("data-theme", "dark");
    if (icon) icon.className = "fa-solid fa-sun";
    if (text) text.textContent = "Light";
  } else {
    document.documentElement.removeAttribute("data-theme");
    if (icon) icon.className = "fa-solid fa-moon";
    if (text) text.textContent = "Dark";
  }
}

function getSavedList(key) {
  try {
    const raw = localStorage.getItem(key);
    const arr = raw ? JSON.parse(raw) : [];
    return Array.isArray(arr) ? arr : [];
  } catch (e) {
    return [];
  }
}

function saveList(key, arr) {
  try {
    localStorage.setItem(key, JSON.stringify(arr.slice(0, 20)));
  } catch (e) {}
}

function setupWatchlistStorage() {
  renderCustomStockWatchlist();
  renderCustomCryptoWatchlist();

  const saveStockBtn = document.getElementById("saveWatchlistBtn");
  if (saveStockBtn) {
    saveStockBtn.addEventListener("click", () => {
      if (!activeStockData || !activeStockData.ticker) return;
      const list = getSavedList("marketpulse_watchlist");
      const idx = list.findIndex((item) => item.ticker === activeStockData.ticker);
      if (idx >= 0) {
        list.splice(idx, 1);
      } else {
        const mkt = (activeStockData.ticker.includes(".NS") || activeStockData.ticker.includes(".BO")) ? "in" : "us";
        list.unshift({ ticker: activeStockData.ticker, label: activeStockData.ticker.split(".")[0], market: mkt });
      }
      saveList("marketpulse_watchlist", list);
      renderCustomStockWatchlist();
      updateSaveWatchlistBtn();
    });
  }

  const saveCryptoBtn = document.getElementById("saveCryptoWatchlistBtn");
  if (saveCryptoBtn) {
    saveCryptoBtn.addEventListener("click", () => {
      if (!activeCryptoData || !activeCryptoData.base_symbol) return;
      const coin = activeCryptoData.base_symbol.toUpperCase();
      const list = getSavedList("marketpulse_crypto_watchlist");
      const idx = list.indexOf(coin);
      if (idx >= 0) list.splice(idx, 1);
      else list.unshift(coin);
      saveList("marketpulse_crypto_watchlist", list);
      renderCustomCryptoWatchlist();
      updateSaveCryptoWatchlistBtn();
    });
  }

  const retryBtn = document.getElementById("errorRetryBtn");
  if (retryBtn) {
    retryBtn.addEventListener("click", () => {
      analyzeStock(lastStockQuery.query, lastStockQuery.market);
    });
  }

  const cryptoRetryBtn = document.getElementById("cryptoRetryBtn");
  if (cryptoRetryBtn) {
    cryptoRetryBtn.addEventListener("click", () => {
      analyzeCrypto(lastCryptoQuery.symbol, lastCryptoQuery.days);
    });
  }
}

function renderCustomStockWatchlist() {
  const bar = document.querySelector("#equitiesView .watchlist-bar");
  if (!bar) return;
  bar.querySelectorAll(".custom-saved-chip").forEach((el) => el.remove());

  const list = getSavedList("marketpulse_watchlist");
  list.forEach((item) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "quick-chip custom-saved-chip";
    btn.setAttribute("data-ticker", item.ticker);
    btn.setAttribute("data-market", item.market || "");
    btn.innerHTML = `<span>★ ${escapeHtml(item.label || item.ticker)}</span><span class="chip-remove" title="Remove">&times;</span>`;
    btn.addEventListener("click", (e) => {
      if (e.target.classList.contains("chip-remove")) {
        e.stopPropagation();
        const updated = getSavedList("marketpulse_watchlist").filter((x) => x.ticker !== item.ticker);
        saveList("marketpulse_watchlist", updated);
        renderCustomStockWatchlist();
        updateSaveWatchlistBtn();
        return;
      }
      tickerInput.value = item.ticker;
      if (item.market) marketFilter.value = item.market;
      analyzeStock(item.ticker, item.market || null);
    });
    bar.appendChild(btn);
  });
}

function renderCustomCryptoWatchlist() {
  const bar = document.querySelector("#cryptoView .watchlist-bar");
  if (!bar) return;
  bar.querySelectorAll(".custom-saved-chip").forEach((el) => el.remove());

  const list = getSavedList("marketpulse_crypto_watchlist");
  list.forEach((coin) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "quick-chip crypto-chip custom-saved-chip";
    btn.setAttribute("data-coin", coin);
    btn.innerHTML = `<span>★ ${escapeHtml(coin)}</span><span class="chip-remove" title="Remove">&times;</span>`;
    btn.addEventListener("click", (e) => {
      if (e.target.classList.contains("chip-remove")) {
        e.stopPropagation();
        const updated = getSavedList("marketpulse_crypto_watchlist").filter((x) => x !== coin);
        saveList("marketpulse_crypto_watchlist", updated);
        renderCustomCryptoWatchlist();
        updateSaveCryptoWatchlistBtn();
        return;
      }
      cryptoInput.value = coin;
      analyzeCrypto(coin, cryptoDays.value);
    });
    bar.appendChild(btn);
  });
}

function updateSaveWatchlistBtn() {
  const icon = document.getElementById("saveWatchlistIcon");
  const text = document.getElementById("saveWatchlistText");
  const btn = document.getElementById("saveWatchlistBtn");
  if (!btn || !activeStockData) return;
  const isSaved = getSavedList("marketpulse_watchlist").some((item) => item.ticker === activeStockData.ticker);
  btn.classList.toggle("saved", isSaved);
  if (icon) icon.className = isSaved ? "fa-solid fa-star" : "fa-regular fa-star";
  if (text) text.textContent = isSaved ? "Saved" : "Watchlist";
}

function updateSaveCryptoWatchlistBtn() {
  const icon = document.getElementById("saveCryptoWatchlistIcon");
  const text = document.getElementById("saveCryptoWatchlistText");
  const btn = document.getElementById("saveCryptoWatchlistBtn");
  if (!btn || !activeCryptoData) return;
  const coin = (activeCryptoData.base_symbol || "").toUpperCase();
  const isSaved = getSavedList("marketpulse_crypto_watchlist").includes(coin);
  btn.classList.toggle("saved", isSaved);
  if (icon) icon.className = isSaved ? "fa-solid fa-star" : "fa-regular fa-star";
  if (text) text.textContent = isSaved ? "Saved" : "Watchlist";
}

/* ==========================================================================
   Authentication (Normal User + Admin Login) & Admin Panel
   ========================================================================== */

let currentAuthMode = "user";
let currentUser = null;

async function initAuth() {
  const authModal = document.getElementById("authModal");
  const adminModal = document.getElementById("adminModal");
  const authOpenBtn = document.getElementById("authOpenBtn");
  const authCloseBtn = document.getElementById("authCloseBtn");
  const logoutBtn = document.getElementById("logoutBtn");
  const adminPanelBtn = document.getElementById("adminPanelBtn");
  const adminCloseBtn = document.getElementById("adminCloseBtn");
  const authForm = document.getElementById("authForm");
  const authErrorBox = document.getElementById("authErrorBox");
  const authClearCacheBtn = document.getElementById("adminClearCacheBtn");

  if (authOpenBtn) authOpenBtn.addEventListener("click", () => openAuthModal("user"));
  if (authCloseBtn) authCloseBtn.addEventListener("click", () => authModal.classList.remove("open"));
  if (adminCloseBtn) adminCloseBtn.addEventListener("click", () => adminModal.classList.remove("open"));

  if (authModal) {
    authModal.addEventListener("click", (e) => {
      if (e.target === authModal) authModal.classList.remove("open");
    });
  }
  if (adminModal) {
    adminModal.addEventListener("click", (e) => {
      if (e.target === adminModal) adminModal.classList.remove("open");
    });
  }

  document.querySelectorAll(".auth-tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => setAuthMode(btn.getAttribute("data-auth-mode")));
  });

  if (authForm) {
    authForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      authErrorBox.style.display = "none";
      const username = document.getElementById("authUsername").value.trim();
      const password = document.getElementById("authPassword").value;

      const endpoint = currentAuthMode === "register" ? "/api/auth/register" : "/api/auth/login";
      const payload = currentAuthMode === "register"
        ? { username, password }
        : { username, password, login_type: currentAuthMode };

      try {
        const res = await fetch(endpoint, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const data = await res.json();
        if (!res.ok) {
          authErrorBox.textContent = data.detail || "Authentication failed.";
          authErrorBox.style.display = "block";
          return;
        }
        currentUser = data.user;
        updateAuthUI();
        authModal.classList.remove("open");
        authForm.reset();
      } catch (err) {
        authErrorBox.textContent = "Network error while contacting auth service.";
        authErrorBox.style.display = "block";
      }
    });
  }

  if (logoutBtn) {
    logoutBtn.addEventListener("click", async () => {
      await fetch("/api/auth/logout", { method: "POST" });
      currentUser = null;
      updateAuthUI();
      if (adminModal) adminModal.classList.remove("open");
    });
  }

  if (adminPanelBtn) {
    adminPanelBtn.addEventListener("click", () => loadAdminOverview());
  }

  if (authClearCacheBtn) {
    authClearCacheBtn.addEventListener("click", async () => {
      await fetch("/api/admin/cache/clear", { method: "POST" });
      loadAdminOverview();
    });
  }

  try {
    const res = await fetch("/api/auth/me");
    const data = await res.json();
    currentUser = data.authenticated ? data.user : null;
    updateAuthUI();
  } catch (e) {
    updateAuthUI();
  }
}

function openAuthModal(mode = "user") {
  setAuthMode(mode);
  const authModal = document.getElementById("authModal");
  const authErrorBox = document.getElementById("authErrorBox");
  if (authErrorBox) authErrorBox.style.display = "none";
  if (authModal) authModal.classList.add("open");
}

function setAuthMode(mode) {
  currentAuthMode = mode;
  document.querySelectorAll(".auth-tab-btn").forEach((b) => {
    b.classList.toggle("active", b.getAttribute("data-auth-mode") === mode);
  });
  const submitText = document.getElementById("authSubmitText");
  const hintBox = document.getElementById("authHintBox");
  const passInput = document.getElementById("authPassword");
  if (mode === "admin") {
    if (submitText) submitText.textContent = "Sign In as Admin";
    if (hintBox) hintBox.innerHTML = "Admin Login requires an administrator account (default: <code>admin</code> / <code>admin123</code> or <code>ADMIN_PASSWORD</code> env var).";
    if (passInput) passInput.setAttribute("autocomplete", "current-password");
  } else if (mode === "register") {
    if (submitText) submitText.textContent = "Create Normal User Account";
    if (hintBox) hintBox.innerHTML = "Choose a username (3–32 chars) and password (min 6 chars) to create a standard user account.";
    if (passInput) passInput.setAttribute("autocomplete", "new-password");
  } else {
    if (submitText) submitText.textContent = "Sign In as User";
    if (hintBox) hintBox.innerHTML = "Demo Normal User: <code>user</code> / <code>user123</code> · Or switch to Register to create your own account.";
    if (passInput) passInput.setAttribute("autocomplete", "current-password");
  }
}

function updateAuthUI() {
  const pill = document.getElementById("authUserPill");
  const unameEl = document.getElementById("authUsernameText");
  const roleTag = document.getElementById("authRoleTag");
  const icon = document.getElementById("authUserIcon");
  const openBtn = document.getElementById("authOpenBtn");
  const logoutBtn = document.getElementById("logoutBtn");
  const adminBtn = document.getElementById("adminPanelBtn");

  if (currentUser) {
    const isAdmin = currentUser.role === "admin";
    if (pill) {
      pill.style.display = "inline-flex";
      pill.classList.toggle("is-admin", isAdmin);
    }
    if (unameEl) unameEl.textContent = currentUser.username;
    if (roleTag) roleTag.textContent = isAdmin ? "ADMIN" : "USER";
    if (icon) icon.className = isAdmin ? "fa-solid fa-shield-halved" : "fa-solid fa-user";
    if (openBtn) openBtn.style.display = "none";
    if (logoutBtn) logoutBtn.style.display = "inline-flex";
    if (adminBtn) adminBtn.style.display = isAdmin ? "inline-flex" : "none";
  } else {
    if (pill) pill.style.display = "none";
    if (openBtn) openBtn.style.display = "inline-flex";
    if (logoutBtn) logoutBtn.style.display = "none";
    if (adminBtn) adminBtn.style.display = "none";
  }
}

async function loadAdminOverview() {
  const adminModal = document.getElementById("adminModal");
  try {
    const res = await fetch("/api/admin/overview");
    if (!res.ok) return;
    const data = await res.json();

    document.getElementById("adminCacheCount").textContent = data.cache_entries;
    document.getElementById("adminUserCount").textContent = data.users.length;
    document.getElementById("adminCacheTtl").textContent = `${Math.round(data.cache_ttl_seconds / 60)}m`;

    const tbody = document.getElementById("adminUsersBody");
    tbody.innerHTML = "";
    data.users.forEach((u) => {
      const tr = document.createElement("tr");
      const actionHtml = u.role === "admin"
        ? `<span style="color: var(--text-muted); font-size: 11px;">Protected</span>`
        : `<button type="button" class="quick-chip toggle-user-btn" data-uname="${escapeHtml(u.username)}">${u.is_active ? "Disable" : "Enable"}</button>`;

      tr.innerHTML = `
        <td>${escapeHtml(u.username)}</td>
        <td><span class="role-tag">${escapeHtml(u.role)}</span></td>
        <td class="${u.is_active ? "up" : "down"}">${u.is_active ? "Active" : "Disabled"}</td>
        <td>${actionHtml}</td>
      `;
      tbody.appendChild(tr);
    });

    tbody.querySelectorAll(".toggle-user-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const uname = btn.getAttribute("data-uname");
        await fetch(`/api/admin/users/${encodeURIComponent(uname)}/toggle`, { method: "POST" });
        loadAdminOverview();
      });
    });

    if (adminModal) adminModal.classList.add("open");
  } catch (e) {}
}

/* ==========================================================================
   Chart Drawing Tools (H-Line, Trend Line, Fib) & Indicator Overlays
   ========================================================================== */

const chartToolsState = {
  equity: {
    activeTool: "pointer",
    pendingPoint: null,
    hoverPoint: null,
    ohlc: [],
    patterns: [],
    indicators: { candles: false, patterns: false, sma20: true, sma50: true, ema12: false, ema26: false, vwap: false, bb: false, donchian: false, pivots: false },
  },
  crypto: {
    activeTool: "pointer",
    pendingPoint: null,
    hoverPoint: null,
    ohlc: [],
    patterns: [],
    indicators: { candles: false, patterns: false, sma20: true, sma50: true, ema12: false, ema26: false, vwap: false, bb: false, donchian: false },
  },
};

function detectCandlestickPatterns(ohlc) {
  const found = [];
  if (!Array.isArray(ohlc) || ohlc.length < 3) return found;

  for (let i = 0; i < ohlc.length; i++) {
    const b = ohlc[i];
    if (!b || b.o == null || b.h == null || b.l == null || b.c == null) continue;
    const range = b.h - b.l;
    if (range <= 0) continue;
    const body = Math.abs(b.c - b.o);
    const upperWick = b.h - Math.max(b.o, b.c);
    const lowerWick = Math.min(b.o, b.c) - b.l;
    const isBull = b.c >= b.o;

    // 3-bar Morning Star / Evening Star (highest priority)
    if (i >= 2 && ohlc[i - 1] && ohlc[i - 2]) {
      const b1 = ohlc[i - 2];
      const b2 = ohlc[i - 1];
      const r1 = b1.h - b1.l;
      const r2 = b2.h - b2.l;
      const body1 = Math.abs(b1.c - b1.o);
      const body2 = Math.abs(b2.c - b2.o);
      const mid1 = (b1.o + b1.c) / 2;

      if (r1 > 0 && r2 > 0 && body1 > r1 * 0.45 && body2 <= r2 * 0.35) {
        if (b1.c < b1.o && isBull && b.c > mid1 && body > range * 0.4) {
          found.push({ index: i, name: "Morning Star", short: "★ MS", bias: "bullish" });
          continue;
        }
        if (b1.c > b1.o && !isBull && b.c < mid1 && body > range * 0.4) {
          found.push({ index: i, name: "Evening Star", short: "★ ES", bias: "bearish" });
          continue;
        }
      }
    }

    // 2-bar Bullish / Bearish Engulfing
    if (i >= 1 && ohlc[i - 1]) {
      const prev = ohlc[i - 1];
      const prevBody = Math.abs(prev.c - prev.o);
      if (prevBody > 0 && body > prevBody * 1.05) {
        if (prev.c < prev.o && isBull && b.o <= prev.c && b.c >= prev.o) {
          found.push({ index: i, name: "Bullish Engulfing", short: "▲ BE", bias: "bullish" });
          continue;
        }
        if (prev.c > prev.o && !isBull && b.o >= prev.c && b.c <= prev.o) {
          found.push({ index: i, name: "Bearish Engulfing", short: "▼ SE", bias: "bearish" });
          continue;
        }
      }
    }

    // Single-bar Hammer / Shooting Star / Doji
    if (body <= range * 0.12) {
      found.push({ index: i, name: "Doji", short: "◆ DJ", bias: "neutral" });
    } else if (lowerWick >= body * 2.0 && upperWick <= body * 0.35) {
      found.push({ index: i, name: "Hammer", short: "▲ HM", bias: "bullish" });
    } else if (upperWick >= body * 2.0 && lowerWick <= body * 0.35) {
      found.push({ index: i, name: "Shooting Star", short: "▼ SS", bias: "bearish" });
    }
  }
  return found;
}

function createCandlestickPlugin(scope) {
  return {
    id: `candles_${scope}`,
    beforeDatasetsDraw(chart) {
      const st = chartToolsState[scope];
      if (!st.indicators.candles) return;
      const { ctx, chartArea, scales } = chart;
      const ohlc = st.ohlc || [];
      if (!chartArea || !scales.x || !scales.y || !ohlc.length) return;

      ctx.save();
      ctx.beginPath();
      ctx.rect(chartArea.left, chartArea.top, chartArea.right - chartArea.left, chartArea.bottom - chartArea.top);
      ctx.clip();

      const validCount = ohlc.filter(Boolean).length || 1;
      const slotW = (chartArea.right - chartArea.left) / Math.max(validCount, 10);
      const bodyW = Math.max(2, Math.min(12, Math.floor(slotW * 0.62)));

      for (let i = 0; i < ohlc.length; i++) {
        const b = ohlc[i];
        if (!b) continue;
        const x = scales.x.getPixelForValue(i);
        const yO = scales.y.getPixelForValue(b.o);
        const yC = scales.y.getPixelForValue(b.c);
        const yH = scales.y.getPixelForValue(b.h);
        const yL = scales.y.getPixelForValue(b.l);
        const isUp = b.c >= b.o;
        const col = isUp ? "#10b981" : "#ef4444";

        ctx.strokeStyle = col;
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        ctx.moveTo(x, yH);
        ctx.lineTo(x, yL);
        ctx.stroke();

        const top = Math.min(yO, yC);
        const height = Math.max(1.5, Math.abs(yC - yO));
        ctx.fillStyle = col;
        ctx.fillRect(x - bodyW / 2, top, bodyW, height);
      }

      ctx.restore();
    },
    afterDatasetsDraw(chart) {
      const st = chartToolsState[scope];
      if (!st.indicators.patterns) {
        st.patterns = [];
        return;
      }
      const { ctx, chartArea, scales } = chart;
      const ohlc = st.ohlc || [];
      if (!chartArea || !scales.x || !scales.y || !ohlc.length) return;

      const patterns = detectCandlestickPatterns(ohlc);
      st.patterns = patterns;
      if (!patterns.length) return;

      ctx.save();
      ctx.beginPath();
      ctx.rect(chartArea.left, chartArea.top, chartArea.right - chartArea.left, chartArea.bottom - chartArea.top);
      ctx.clip();

      ctx.font = "700 9.5px 'JetBrains Mono', monospace";
      let lastDrawnX = -999;
      patterns.forEach((p) => {
        const b = ohlc[p.index];
        if (!b) return;
        const x = scales.x.getPixelForValue(p.index);
        if (x - lastDrawnX < 28) return; // avoid label crowding
        lastDrawnX = x;

        const isBear = p.bias === "bearish";
        const isBull = p.bias === "bullish";
        const bg = isBull ? "#059669" : isBear ? "#dc2626" : "#64748b";
        const yAnchor = isBear
          ? Math.max(chartArea.top + 18, scales.y.getPixelForValue(b.h) - 16)
          : Math.min(chartArea.bottom - 18, scales.y.getPixelForValue(b.l) + 14);

        const tw = ctx.measureText(p.short).width + 8;
        const bx = Math.min(Math.max(x - tw / 2, chartArea.left + 2), chartArea.right - tw - 2);
        const by = yAnchor - 8;

        ctx.fillStyle = bg;
        ctx.fillRect(bx, by, tw, 15);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(p.short, bx + 4, by + 11);
      });

      const latest = patterns[patterns.length - 1];
      const hintEl = document.getElementById(scope === "equity" ? "equityToolHint" : "cryptoToolHint");
      if (hintEl && latest && st.activeTool === "pointer") {
        const dt = chart.data.labels[latest.index] || "";
        hintEl.textContent = `Pattern detected: ${latest.name} (${latest.bias}) on ${dt} • ${patterns.length} total in view.`;
      }

      ctx.restore();
    },
  };
}

function computeVWAP(prices, volumes, period = 20) {
  const res = new Array(prices.length).fill(null);
  for (let i = 0; i < prices.length; i++) {
    if (prices[i] === null || prices[i] === undefined || isNaN(prices[i])) continue;
    const start = Math.max(0, i - period + 1);
    let pvSum = 0;
    let vSum = 0;
    for (let j = start; j <= i; j++) {
      const p = prices[j];
      const v = volumes[j] || 0;
      if (p !== null && !isNaN(p) && v > 0) {
        pvSum += p * v;
        vSum += v;
      }
    }
    res[i] = vSum > 0 ? pvSum / vSum : prices[i];
  }
  return res;
}

function computeDonchian(prices, period = 20) {
  const upper = new Array(prices.length).fill(null);
  const lower = new Array(prices.length).fill(null);
  for (let i = period - 1; i < prices.length; i++) {
    const slice = prices.slice(i - period + 1, i + 1).filter((v) => v !== null && !isNaN(v));
    if (slice.length < 5) continue;
    upper[i] = Math.max(...slice);
    lower[i] = Math.min(...slice);
  }
  return { upper, lower };
}

function computeEMA(prices, period) {
  const res = new Array(prices.length).fill(null);
  const k = 2 / (period + 1);
  let ema = null;
  for (let i = 0; i < prices.length; i++) {
    const p = prices[i];
    if (p === null || p === undefined || isNaN(p)) continue;
    ema = ema === null ? p : p * k + ema * (1 - k);
    res[i] = ema;
  }
  return res;
}

function computeBollinger(prices, period = 20, mult = 2) {
  const upper = new Array(prices.length).fill(null);
  const lower = new Array(prices.length).fill(null);
  for (let i = period - 1; i < prices.length; i++) {
    const slice = prices.slice(i - period + 1, i + 1).filter((v) => v !== null && !isNaN(v));
    if (slice.length < period) continue;
    const mean = slice.reduce((a, b) => a + b, 0) / slice.length;
    const variance = slice.reduce((a, b) => a + Math.pow(b - mean, 2), 0) / slice.length;
    const std = Math.sqrt(variance);
    upper[i] = mean + mult * std;
    lower[i] = mean - mult * std;
  }
  return { upper, lower };
}

function getDrawingsKey(ticker) {
  return `marketpulse_drawings_${(ticker || "DEFAULT").toUpperCase()}`;
}

function loadDrawings(ticker) {
  try {
    const raw = localStorage.getItem(getDrawingsKey(ticker));
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed : [];
  } catch (e) {
    return [];
  }
}

function saveDrawings(ticker, list) {
  try {
    localStorage.setItem(getDrawingsKey(ticker), JSON.stringify(list.slice(-50)));
  } catch (e) {}
}

function createDrawingsPlugin(scope, getTickerFn, formatPriceFn) {
  return {
    id: `drawings_${scope}`,
    afterDatasetsDraw(chart) {
      const { ctx, chartArea, scales } = chart;
      if (!chartArea || !scales.x || !scales.y) return;

      const ticker = getTickerFn();
      const drawings = loadDrawings(ticker);
      const state = chartToolsState[scope];

      ctx.save();
      ctx.beginPath();
      ctx.rect(chartArea.left, chartArea.top, chartArea.right - chartArea.left, chartArea.bottom - chartArea.top);
      ctx.clip();

      const xForDate = (dateStr) => {
        const idx = chart.data.labels.indexOf(dateStr);
        if (idx >= 0) return scales.x.getPixelForValue(idx);
        if (chart.data.labels.length && dateStr < chart.data.labels[0]) return chartArea.left;
        return chartArea.right;
      };

      const drawHLine = (price, color = "#d97706") => {
        const y = scales.y.getPixelForValue(price);
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.5;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(chartArea.left, y);
        ctx.lineTo(chartArea.right, y);
        ctx.stroke();
        ctx.setLineDash([]);

        const label = formatPriceFn(price);
        ctx.font = "600 10px 'JetBrains Mono', monospace";
        const tw = ctx.measureText(label).width + 10;
        const boxY = Math.min(Math.max(y - 9, chartArea.top + 2), chartArea.bottom - 18);
        ctx.fillStyle = color;
        ctx.fillRect(chartArea.right - tw - 2, boxY, tw, 17);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(label, chartArea.right - tw + 3, boxY + 12);
      };

      const drawVLine = (dateStr, color = "#0284c7") => {
        const x = xForDate(dateStr);
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(x, chartArea.top);
        ctx.lineTo(x, chartArea.bottom);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.font = "600 10px 'JetBrains Mono', monospace";
        const tw = ctx.measureText(dateStr).width + 10;
        const boxX = Math.min(Math.max(x - tw / 2, chartArea.left + 2), chartArea.right - tw - 2);
        ctx.fillStyle = color;
        ctx.fillRect(boxX, chartArea.bottom - 19, tw, 17);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(dateStr, boxX + 5, chartArea.bottom - 7);
      };

      const drawTrend = (p1, p2, dashed = false, extendRay = false) => {
        const x1 = xForDate(p1.date);
        const y1 = scales.y.getPixelForValue(p1.price);
        const x2 = xForDate(p2.date);
        const y2 = scales.y.getPixelForValue(p2.price);

        let endX = x2;
        let endY = y2;
        if (extendRay && Math.abs(x2 - x1) > 1) {
          const dx = x2 - x1;
          const dy = y2 - y1;
          const targetX = dx > 0 ? chartArea.right : chartArea.left;
          const t = (targetX - x1) / dx;
          endX = targetX;
          endY = y1 + dy * t;
        }

        ctx.strokeStyle = extendRay ? "#9333ea" : "#2563eb";
        ctx.lineWidth = 2;
        ctx.setLineDash(dashed ? [4, 4] : []);
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(endX, endY);
        ctx.stroke();
        ctx.setLineDash([]);

        [ [x1, y1], [x2, y2] ].forEach(([ax, ay]) => {
          ctx.fillStyle = extendRay ? "#9333ea" : "#2563eb";
          ctx.beginPath();
          ctx.arc(ax, ay, 3.5, 0, Math.PI * 2);
          ctx.fill();
        });
      };

      const drawRect = (p1, p2, dashed = false) => {
        const x1 = xForDate(p1.date);
        const y1 = scales.y.getPixelForValue(p1.price);
        const x2 = xForDate(p2.date);
        const y2 = scales.y.getPixelForValue(p2.price);
        const rx = Math.min(x1, x2);
        const ry = Math.min(y1, y2);
        const rw = Math.max(4, Math.abs(x2 - x1));
        const rh = Math.max(4, Math.abs(y2 - y1));

        ctx.fillStyle = "rgba(124, 58, 237, 0.12)";
        ctx.fillRect(rx, ry, rw, rh);
        ctx.strokeStyle = "#7c3aed";
        ctx.lineWidth = 1.5;
        ctx.setLineDash(dashed ? [4, 3] : []);
        ctx.strokeRect(rx, ry, rw, rh);
        ctx.setLineDash([]);
      };

      const drawMeasure = (p1, p2) => {
        const x1 = xForDate(p1.date);
        const y1 = scales.y.getPixelForValue(p1.price);
        const x2 = xForDate(p2.date);
        const y2 = scales.y.getPixelForValue(p2.price);
        const isUp = p2.price >= p1.price;
        const fillCol = isUp ? "rgba(16, 185, 129, 0.14)" : "rgba(239, 68, 68, 0.14)";
        const strokeCol = isUp ? "#059669" : "#dc2626";

        const rx = Math.min(x1, x2);
        const ry = Math.min(y1, y2);
        const rw = Math.max(2, Math.abs(x2 - x1));
        const rh = Math.max(2, Math.abs(y2 - y1));

        ctx.fillStyle = fillCol;
        ctx.fillRect(rx, ry, rw, rh);
        ctx.strokeStyle = strokeCol;
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 3]);
        ctx.strokeRect(rx, ry, rw, rh);
        ctx.setLineDash([]);

        const idx1 = chart.data.labels.indexOf(p1.date);
        const idx2 = chart.data.labels.indexOf(p2.date);
        const bars = (idx1 >= 0 && idx2 >= 0) ? Math.abs(idx2 - idx1) : 0;
        const diff = p2.price - p1.price;
        const pct = p1.price > 0 ? (diff / p1.price) * 100 : 0;
        const label = `${diff >= 0 ? "+" : ""}${formatPriceFn(diff)} (${pct >= 0 ? "+" : ""}${pct.toFixed(2)}%) • ${bars} bars`;

        ctx.font = "600 10px 'JetBrains Mono', monospace";
        const tw = ctx.measureText(label).width + 12;
        const bx = Math.min(Math.max(rx + rw / 2 - tw / 2, chartArea.left + 4), chartArea.right - tw - 4);
        const by = Math.max(chartArea.top + 4, ry - 22);
        ctx.fillStyle = strokeCol;
        ctx.fillRect(bx, by, tw, 18);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(label, bx + 6, by + 12.5);
      };

      const drawNote = (p, text) => {
        if (!text) return;
        const x = xForDate(p.date);
        const y = scales.y.getPixelForValue(p.price);

        ctx.fillStyle = "#f59e0b";
        ctx.beginPath();
        ctx.arc(x, y, 4, 0, Math.PI * 2);
        ctx.fill();

        ctx.font = "600 11px 'Plus Jakarta Sans', sans-serif";
        const tw = ctx.measureText(text).width + 14;
        const bx = Math.min(Math.max(x + 6, chartArea.left + 4), chartArea.right - tw - 4);
        const by = Math.max(chartArea.top + 4, y - 24);
        ctx.fillStyle = "rgba(15, 23, 42, 0.9)";
        ctx.fillRect(bx, by, tw, 20);
        ctx.strokeStyle = "#f59e0b";
        ctx.lineWidth = 1;
        ctx.strokeRect(bx, by, tw, 20);
        ctx.fillStyle = "#fef3c7";
        ctx.fillText(text, bx + 7, by + 14);
      };

      const drawFib = (p1, p2) => {
        const levels = [0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0];
        const xStart = Math.min(xForDate(p1.date), xForDate(p2.date));
        const xEnd = Math.max(xForDate(p1.date), xForDate(p2.date));
        const span = Math.max(xEnd - xStart, 80);

        levels.forEach((lvl) => {
          const px = p1.price + (p2.price - p1.price) * lvl;
          const y = scales.y.getPixelForValue(px);
          ctx.strokeStyle = lvl === 0.5 || lvl === 0.618 ? "#059669" : "rgba(107, 114, 128, 0.75)";
          ctx.lineWidth = lvl === 0.5 || lvl === 0.618 ? 1.5 : 1;
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.moveTo(xStart, y);
          ctx.lineTo(Math.min(xStart + span, chartArea.right), y);
          ctx.stroke();
          ctx.setLineDash([]);

          ctx.font = "600 10px 'JetBrains Mono', monospace";
          ctx.fillStyle = lvl === 0.5 || lvl === 0.618 ? "#059669" : "#6b7280";
          ctx.fillText(`${(lvl * 100).toFixed(1)}% (${formatPriceFn(px)})`, xStart + 4, y - 3);
        });
      };

      drawings.forEach((d) => {
        if (d.type === "hline") drawHLine(d.price);
        else if (d.type === "vline") drawVLine(d.date);
        else if (d.type === "trend") drawTrend(d.p1, d.p2, false, false);
        else if (d.type === "ray") drawTrend(d.p1, d.p2, false, true);
        else if (d.type === "rect") drawRect(d.p1, d.p2, false);
        else if (d.type === "measure") drawMeasure(d.p1, d.p2);
        else if (d.type === "text") drawNote(d.p1, d.text);
        else if (d.type === "fib") drawFib(d.p1, d.p2);
      });

      // Live rubber-band preview when placing 2nd point
      if (state.pendingPoint && state.hoverPoint) {
        if (state.activeTool === "trend") drawTrend(state.pendingPoint, state.hoverPoint, true, false);
        else if (state.activeTool === "ray") drawTrend(state.pendingPoint, state.hoverPoint, true, true);
        else if (state.activeTool === "rect") drawRect(state.pendingPoint, state.hoverPoint, true);
        else if (state.activeTool === "measure") drawMeasure(state.pendingPoint, state.hoverPoint);
        else if (state.activeTool === "fib") drawFib(state.pendingPoint, state.hoverPoint);
      }

      // Precision crosshair + compact top-left coordinate pill while drawing (no blocking tooltip card)
      if (state.activeTool !== "pointer" && state.hoverPoint) {
        const hx = xForDate(state.hoverPoint.date);
        const hy = scales.y.getPixelForValue(state.hoverPoint.price);

        ctx.strokeStyle = "rgba(124, 58, 237, 0.4)";
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(hx, chartArea.top);
        ctx.lineTo(hx, chartArea.bottom);
        ctx.moveTo(chartArea.left, hy);
        ctx.lineTo(chartArea.right, hy);
        ctx.stroke();
        ctx.setLineDash([]);

        let readout = `${state.hoverPoint.date}  •  ${formatPriceFn(state.hoverPoint.price)}`;
        if (state.pendingPoint && ["trend", "ray", "measure"].includes(state.activeTool) && state.pendingPoint.price > 0) {
          const pct = ((state.hoverPoint.price - state.pendingPoint.price) / state.pendingPoint.price) * 100;
          readout += `  (${pct >= 0 ? "+" : ""}${pct.toFixed(2)}%)`;
        }
        ctx.font = "600 11px 'JetBrains Mono', monospace";
        const pw = ctx.measureText(readout).width + 14;
        const px = chartArea.left + 8;
        const py = chartArea.top + 8;
        ctx.fillStyle = "rgba(15, 23, 42, 0.84)";
        ctx.fillRect(px, py, pw, 22);
        ctx.strokeStyle = "rgba(124, 58, 237, 0.55)";
        ctx.lineWidth = 1;
        ctx.strokeRect(px, py, pw, 22);
        ctx.fillStyle = "#f8fafc";
        ctx.fillText(readout, px + 7, py + 15);
      }

      ctx.restore();
    },
  };
}

function setupChartTools() {
  const setHint = (scope, msg) => {
    const el = document.getElementById(scope === "equity" ? "equityToolHint" : "cryptoToolHint");
    if (el) el.textContent = msg;
  };

  const getChartObj = (scope) => (scope === "equity" ? priceChartInstance : cryptoChartInstance);
  const getTicker = (scope) => (scope === "equity"
    ? (activeStockData ? activeStockData.ticker : "EQUITY")
    : (activeCryptoData ? activeCryptoData.symbol : "CRYPTO"));

  const redrawScope = (scope, rebuildDatasets = false) => {
    if (rebuildDatasets) {
      chartToolsState[scope].pendingPoint = null;
      chartToolsState[scope].hoverPoint = null;
      if (scope === "equity" && fullChartData && activeStockData) {
        renderFilteredChart(fullChartData, activeStockData.currency_sym || "$", currentTimeframe);
      } else if (scope === "crypto" && activeCryptoData) {
        renderCryptoChart(activeCryptoData);
      }
      return;
    }
    const ch = getChartObj(scope);
    if (ch) {
      if (ch.options && ch.options.plugins && ch.options.plugins.tooltip) {
        const isPointer = chartToolsState[scope].activeTool === "pointer";
        ch.options.plugins.tooltip.enabled = isPointer;
        if (!isPointer && ch.tooltip && typeof ch.tooltip.setActiveElements === "function") {
          ch.tooltip.setActiveElements([], { x: 0, y: 0 });
        }
      }
      ch.update("none");
    }
  };

  const toolHints = {
    pointer: "Hover chart to inspect prices, or select a drawing tool above.",
    hline: "Click anywhere on the chart to place a Horizontal Price Line.",
    vline: "Click anywhere on the chart to place a Vertical Date Line.",
    trend: "Click the start point of your Trend Line (Esc or right-click to cancel).",
    ray: "Click the start point of your Extended Ray (Esc or right-click to cancel).",
    rect: "Click the first corner of your Support/Resistance Zone (Esc to cancel).",
    fib: "Click the swing high/low start point for Fibonacci Retracement (Esc to cancel).",
    measure: "Click the start point to measure price change and bar count.",
    text: "Click anywhere on the chart to pin a custom text note.",
  };

  // Drawing tool buttons
  document.querySelectorAll(".draw-tool-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const scope = btn.getAttribute("data-scope");
      const tool = btn.getAttribute("data-tool");
      const st = chartToolsState[scope];
      st.activeTool = tool;
      st.pendingPoint = null;
      st.hoverPoint = null;

      document.querySelectorAll(`.draw-tool-btn[data-scope="${scope}"]`).forEach((b) => {
        b.classList.toggle("active", b === btn);
      });

      const canvas = document.getElementById(scope === "equity" ? "priceChart" : "cryptoChart");
      if (canvas) canvas.classList.toggle("tool-crosshair", tool !== "pointer");

      setHint(scope, toolHints[tool] || toolHints.pointer);
      redrawScope(scope);
    });
  });

  const fitYToVisible = (scope, ch, minIdx, maxIdx) => {
    if (!ch || !ch.options || !ch.options.scales || !ch.options.scales.y) return;
    if (minIdx <= 0 && maxIdx >= ch.data.labels.length - 1) {
      delete ch.options.scales.y.min;
      delete ch.options.scales.y.max;
      return;
    }
    const ohlc = chartToolsState[scope].ohlc || [];
    let lo = Infinity;
    let hi = -Infinity;
    for (let i = Math.max(0, Math.floor(minIdx)); i <= Math.min(ch.data.labels.length - 1, Math.ceil(maxIdx)); i++) {
      const b = ohlc[i];
      if (b && b.l != null && b.h != null) {
        if (b.l < lo) lo = b.l;
        if (b.h > hi) hi = b.h;
      } else {
        const v = ch.data.datasets[0]?.data[i];
        if (typeof v === "number" && !isNaN(v)) {
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
      }
    }
    if (isFinite(lo) && isFinite(hi) && hi >= lo) {
      const pad = Math.max((hi - lo) * 0.06, hi * 0.005);
      ch.options.scales.y.min = lo - pad;
      ch.options.scales.y.max = hi + pad;
    }
  };

  const applyZoomWindow = (scope, newMin, newMax, autoFitY = true) => {
    const ch = getChartObj(scope);
    if (!ch || !ch.data || !ch.data.labels.length) return;
    const total = ch.data.labels.length;
    const minSpan = Math.min(10, total - 1);
    let minI = Math.round(newMin);
    let maxI = Math.round(newMax);
    if (maxI - minI < minSpan) {
      const mid = (minI + maxI) / 2;
      minI = Math.round(mid - minSpan / 2);
      maxI = minI + minSpan;
    }
    if (minI < 0) {
      maxI = Math.min(total - 1, maxI - minI);
      minI = 0;
    }
    if (maxI > total - 1) {
      minI = Math.max(0, minI - (maxI - (total - 1)));
      maxI = total - 1;
    }
    if (minI <= 0 && maxI >= total - 1) {
      delete ch.options.scales.x.min;
      delete ch.options.scales.x.max;
    } else {
      ch.options.scales.x.min = minI;
      ch.options.scales.x.max = maxI;
    }
    if (autoFitY) fitYToVisible(scope, ch, minI, maxI);
    ch.update("none");
  };

  const zoomByFactor = (scope, factor, anchorRatio = 0.5) => {
    const ch = getChartObj(scope);
    if (!ch || !ch.data || !ch.data.labels.length) return;
    const total = ch.data.labels.length;
    const curMin = typeof ch.options.scales.x.min === "number" ? ch.options.scales.x.min : 0;
    const curMax = typeof ch.options.scales.x.max === "number" ? ch.options.scales.x.max : total - 1;
    const span = Math.max(1, curMax - curMin);
    const nextSpan = Math.max(Math.min(10, total - 1), Math.min(total - 1, span * factor));
    const anchor = curMin + span * anchorRatio;
    const newMin = anchor - nextSpan * anchorRatio;
    applyZoomWindow(scope, newMin, newMin + nextSpan, true);
  };

  const resetZoom = (scope) => {
    const ch = getChartObj(scope);
    if (!ch || !ch.options || !ch.options.scales) return;
    delete ch.options.scales.x.min;
    delete ch.options.scales.x.max;
    delete ch.options.scales.y.min;
    delete ch.options.scales.y.max;
    ch.update("none");
    setHint(scope, "Zoom and price scale reset.");
  };

  const toggleExpandChart = (scope, forceClose = false) => {
    const container = document.querySelector(`.chart-container[data-scope="${scope}"]`);
    const card = container ? container.closest(".card") : null;
    if (!card) return;
    const shouldExpand = forceClose ? false : !card.classList.contains("chart-card-expanded");
    card.classList.toggle("chart-card-expanded", shouldExpand);
    const btn = document.querySelector(`.draw-action-btn[data-scope="${scope}"][data-action="expand"]`);
    if (btn) {
      btn.innerHTML = shouldExpand
        ? `<i class="fa-solid fa-compress"></i><span>Collapse</span>`
        : `<i class="fa-solid fa-expand"></i><span>Expand</span>`;
    }
    const ch = getChartObj(scope);
    if (ch) setTimeout(() => ch.resize(), 40);
  };

  // Vertical stretch handle under each chart
  document.querySelectorAll(".chart-resize-handle").forEach((handle) => {
    const scope = handle.getAttribute("data-scope");
    const container = handle.closest(".chart-container");
    if (!container) return;

    const startStretch = (startY) => {
      const startH = container.getBoundingClientRect().height;
      const onMove = (clientY) => {
        const nextH = Math.max(240, Math.min(window.innerHeight * 0.85, startH + (clientY - startY)));
        container.style.height = `${Math.round(nextH)}px`;
        const ch = getChartObj(scope);
        if (ch) ch.resize();
      };
      const onMouseMove = (ev) => onMove(ev.clientY);
      const onTouchMove = (ev) => {
        if (ev.touches && ev.touches[0]) onMove(ev.touches[0].clientY);
      };
      const onUp = () => {
        document.removeEventListener("mousemove", onMouseMove);
        document.removeEventListener("mouseup", onUp);
        document.removeEventListener("touchmove", onTouchMove);
        document.removeEventListener("touchend", onUp);
      };
      document.addEventListener("mousemove", onMouseMove);
      document.addEventListener("mouseup", onUp);
      document.addEventListener("touchmove", onTouchMove, { passive: true });
      document.addEventListener("touchend", onUp);
    };

    handle.addEventListener("mousedown", (e) => {
      e.preventDefault();
      startStretch(e.clientY);
    });
    handle.addEventListener("touchstart", (e) => {
      if (e.touches && e.touches[0]) startStretch(e.touches[0].clientY);
    }, { passive: true });
  });

  // Undo / Clear / Export / Zoom / Expand buttons
  document.querySelectorAll(".draw-action-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const scope = btn.getAttribute("data-scope");
      const action = btn.getAttribute("data-action");
      const ticker = getTicker(scope);
      const list = loadDrawings(ticker);
      chartToolsState[scope].pendingPoint = null;
      if (action === "undo" && list.length) {
        list.pop();
        saveDrawings(ticker, list);
        redrawScope(scope);
      } else if (action === "clear") {
        saveDrawings(ticker, []);
        redrawScope(scope);
      } else if (action === "export") {
        const ch = getChartObj(scope);
        if (ch && ch.canvas) {
          const link = document.createElement("a");
          link.download = `${ticker.replace(/[^a-zA-Z0-9._-]/g, "_")}-chart.png`;
          link.href = ch.canvas.toDataURL("image/png", 1.0);
          link.click();
          setHint(scope, `Exported ${ticker} chart PNG.`);
        }
      } else if (action === "zoom-in") {
        zoomByFactor(scope, 0.72, 0.75);
      } else if (action === "zoom-out") {
        zoomByFactor(scope, 1.38, 0.75);
      } else if (action === "zoom-reset") {
        resetZoom(scope);
      } else if (action === "expand") {
        toggleExpandChart(scope);
      }
    });
  });

  // Indicator overlay toggles
  document.querySelectorAll(".ind-toggle-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const scope = btn.getAttribute("data-scope");
      const ind = btn.getAttribute("data-ind");
      const flags = chartToolsState[scope].indicators;
      flags[ind] = !flags[ind];
      btn.classList.toggle("ind-active", flags[ind]);
      redrawScope(scope, true);
    });
  });

  // Canvas pointer events for both Equity and Crypto charts
  [
    { scope: "equity", canvasId: "priceChart" },
    { scope: "crypto", canvasId: "cryptoChart" },
  ].forEach(({ scope, canvasId }) => {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;

    const getChartPoint = (e) => {
      const ch = getChartObj(scope);
      if (!ch || !ch.chartArea) return null;
      const rect = canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      const { left, right, top, bottom } = ch.chartArea;
      if (x < left || x > right || y < top || y > bottom) return null;
      const idx = Math.max(0, Math.min(ch.data.labels.length - 1, Math.round(ch.scales.x.getValueForPixel(x))));
      const price = ch.scales.y.getValueForPixel(y);
      return { date: ch.data.labels[idx], price };
    };

    canvas.addEventListener("wheel", (e) => {
      const ch = getChartObj(scope);
      if (!ch || !ch.chartArea) return;
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const { left, right } = ch.chartArea;
      const ratio = Math.max(0, Math.min(1, (x - left) / Math.max(1, right - left)));
      zoomByFactor(scope, e.deltaY < 0 ? 0.8 : 1.25, ratio);
    }, { passive: false });

    canvas.addEventListener("dblclick", () => {
      if (chartToolsState[scope].activeTool === "pointer") {
        resetZoom(scope);
      }
    });

    let dragState = null;
    canvas.addEventListener("mousedown", (e) => {
      if (e.button !== 0 || chartToolsState[scope].activeTool !== "pointer") return;
      const ch = getChartObj(scope);
      if (!ch || !ch.chartArea || !ch.data.labels.length) return;
      const rect = canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const total = ch.data.labels.length;

      if (x > ch.chartArea.right) {
        dragState = {
          mode: "ystretch",
          startY: e.clientY,
          yMin: ch.scales.y.min,
          yMax: ch.scales.y.max,
        };
      } else if (x >= ch.chartArea.left) {
        const curMin = typeof ch.options.scales.x.min === "number" ? ch.options.scales.x.min : 0;
        const curMax = typeof ch.options.scales.x.max === "number" ? ch.options.scales.x.max : total - 1;
        dragState = {
          mode: "pan",
          startX: e.clientX,
          curMin,
          curMax,
          plotWidth: Math.max(1, ch.chartArea.right - ch.chartArea.left),
        };
      }
    });

    window.addEventListener("mousemove", (e) => {
      if (!dragState) return;
      const ch = getChartObj(scope);
      if (!ch) return;
      if (dragState.mode === "pan") {
        const span = dragState.curMax - dragState.curMin;
        const dxBars = ((e.clientX - dragState.startX) / dragState.plotWidth) * span;
        applyZoomWindow(scope, dragState.curMin - dxBars, dragState.curMax - dxBars, true);
      } else if (dragState.mode === "ystretch") {
        const mid = (dragState.yMin + dragState.yMax) / 2;
        const half = (dragState.yMax - dragState.yMin) / 2;
        const scale = Math.max(0.25, Math.min(4, 1 + (e.clientY - dragState.startY) * 0.006));
        ch.options.scales.y.min = mid - half * scale;
        ch.options.scales.y.max = mid + half * scale;
        ch.update("none");
      }
    });

    window.addEventListener("mouseup", () => {
      dragState = null;
    });

    canvas.addEventListener("mousemove", (e) => {
      const st = chartToolsState[scope];
      if (st.activeTool === "pointer") return;
      const pt = getChartPoint(e);
      if (pt) {
        st.hoverPoint = pt;
        redrawScope(scope);
      } else if (st.hoverPoint) {
        st.hoverPoint = null;
        redrawScope(scope);
      }
    });

    canvas.addEventListener("mouseleave", () => {
      const st = chartToolsState[scope];
      if (st.hoverPoint) {
        st.hoverPoint = null;
        redrawScope(scope);
      }
    });

    canvas.addEventListener("contextmenu", (e) => {
      const st = chartToolsState[scope];
      if (st.pendingPoint) {
        e.preventDefault();
        st.pendingPoint = null;
        setHint(scope, toolHints[st.activeTool] || toolHints.pointer);
        redrawScope(scope);
      }
    });

    canvas.addEventListener("click", (e) => {
      const st = chartToolsState[scope];
      if (st.activeTool === "pointer") return;
      const pt = getChartPoint(e);
      if (!pt) return;

      const ticker = getTicker(scope);
      const list = loadDrawings(ticker);

      if (st.activeTool === "hline") {
        list.push({ type: "hline", price: pt.price });
        saveDrawings(ticker, list);
        redrawScope(scope);
        return;
      }

      if (st.activeTool === "vline") {
        list.push({ type: "vline", date: pt.date });
        saveDrawings(ticker, list);
        redrawScope(scope);
        return;
      }

      if (st.activeTool === "text") {
        const note = window.prompt("Enter chart annotation (e.g., Breakout, Support, Earnings):", "");
        if (note && note.trim()) {
          list.push({ type: "text", p1: pt, text: note.trim().slice(0, 48) });
          saveDrawings(ticker, list);
          redrawScope(scope);
        }
        return;
      }

      if (["trend", "ray", "rect", "fib", "measure"].includes(st.activeTool)) {
        if (!st.pendingPoint) {
          st.pendingPoint = pt;
          st.hoverPoint = pt;
          setHint(scope, "Click the second point to finish drawing (Esc or right-click to cancel).");
          redrawScope(scope);
        } else {
          list.push({ type: st.activeTool, p1: st.pendingPoint, p2: pt });
          saveDrawings(ticker, list);
          st.pendingPoint = null;
          st.hoverPoint = null;
          setHint(scope, "Drawing saved. Click again to draw another or switch to Cursor.");
          redrawScope(scope);
        }
      }
    });
  });

  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    ["equity", "crypto"].forEach((scope) => {
      toggleExpandChart(scope, true);
      const st = chartToolsState[scope];
      if (st.pendingPoint) {
        st.pendingPoint = null;
        setHint(scope, toolHints[st.activeTool] || toolHints.pointer);
        redrawScope(scope);
      }
    });
  });
}
