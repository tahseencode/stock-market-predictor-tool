"""
Gemini AI analyst integration and interactive CLI interface.
"""

import argparse
import os
import sys
from typing import Any, Dict, Optional

from data import PredictionUpstreamError, resolve_ticker
from model import format_prediction_report, predict_stock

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
