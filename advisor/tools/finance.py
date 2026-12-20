"""Financial Advisor tools: live market data (Yahoo Finance via yfinance),
technical/risk analytics and planning calculators."""

from __future__ import annotations

import math

import pandas as pd
from langchain_core.tools import tool

import re

from ..security import ValidationError
from . import viz
from .common import clamp_int, tool_error, truncate

_TICKER_RE = re.compile(r"^[A-Z0-9^][A-Z0-9.\-=^]{0,14}$")
_PERIODS = {"1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "ytd", "max"}


def clean_ticker(ticker: str) -> str:
    t = (ticker or "").upper().strip()
    if not _TICKER_RE.match(t):
        raise ValidationError(f"'{ticker}' is not a valid Yahoo Finance symbol")
    return t


def clean_period(period: str) -> str:
    p = (period or "1y").lower().strip()
    if p not in _PERIODS:
        raise ValidationError(f"period must be one of {sorted(_PERIODS)}")
    return p

TRADING_DAYS = 252


def _fmt_big(x) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    for unit, div in (("T", 1e12), ("B", 1e9), ("M", 1e6)):
        if abs(x) >= div:
            return f"{x / div:,.2f}{unit}"
    return f"{x:,.2f}"


def compute_indicators(close: pd.Series) -> dict:
    """Pure function (unit-tested): trend, momentum and risk metrics from closing prices."""
    close = close.dropna()
    rets = close.pct_change().dropna()
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, float("nan"))
    rsi = (100 - 100 / (1 + rs)).fillna(100)
    running_max = close.cummax()
    drawdown = (close / running_max - 1).min()
    sma = {n: (close.rolling(n).mean().iloc[-1] if len(close) >= n else None) for n in (20, 50, 200)}
    vol = rets.std() * math.sqrt(TRADING_DAYS) if len(rets) > 1 else float("nan")
    years = max(len(rets) / TRADING_DAYS, 1e-9)
    total = close.iloc[-1] / close.iloc[0] - 1
    cagr = (1 + total) ** (1 / years) - 1 if years >= 0.25 else float("nan")
    sharpe = (rets.mean() * TRADING_DAYS) / vol if vol and not math.isnan(vol) and vol > 0 else float("nan")
    last = close.iloc[-1]
    if sma[50] and sma[200]:
        trend = "uptrend (price > 50d > 200d SMA)" if last > sma[50] > sma[200] else \
                "downtrend (price < 50d < 200d SMA)" if last < sma[50] < sma[200] else "mixed / sideways"
    elif sma[20]:
        trend = "above 20d SMA" if last > sma[20] else "below 20d SMA"
    else:
        trend = "insufficient history"
    return {
        "last": float(last), "total_return": float(total), "cagr": float(cagr),
        "volatility": float(vol), "sharpe_rf0": float(sharpe), "max_drawdown": float(drawdown),
        "rsi14": float(rsi.iloc[-1]), "sma": sma, "trend": trend,
    }


def project_investment(initial: float, monthly: float, annual_return_pct: float,
                       years: int, inflation_pct: float = 2.5) -> dict:
    """Pure function (unit-tested): future value with monthly compounding."""
    r = annual_return_pct / 100 / 12
    n = int(years * 12)
    fv_initial = initial * (1 + r) ** n
    fv_contrib = monthly * (((1 + r) ** n - 1) / r) if r else monthly * n
    fv = fv_initial + fv_contrib
    contributed = initial + monthly * n
    real = fv / (1 + inflation_pct / 100) ** years
    return {"future_value": fv, "contributed": contributed, "growth": fv - contributed,
            "real_value": real}


@tool(response_format="content_and_artifact")
def get_stock_quote(ticker: str) -> tuple[str, dict | None]:
    """Get a live quote and key fundamentals for a stock, ETF, index (^GSPC),
    crypto (BTC-USD) or FX pair (EURUSD=X): price, day change, market cap,
    P/E, dividend yield, 52-week range, sector.

    Args:
        ticker: Yahoo Finance symbol, e.g. "AAPL", "VOO", "^GSPC", "BTC-USD".
    """
    try:
        import yfinance as yf

        ticker = clean_ticker(ticker)
        t = yf.Ticker(ticker)
        fi = t.fast_info
        price, prev = fi.get("lastPrice"), fi.get("previousClose")
        try:
            info = t.info or {}
        except Exception:
            info = {}
        if price is None:
            return f"No market data found for '{ticker}'. Check the symbol.", None
        chg = (price / prev - 1) * 100 if prev else float("nan")
        dy = info.get("dividendYield")
        lo52, hi52 = fi.get("yearLow"), fi.get("yearHigh")
        art = (viz.gauge(f"{ticker.upper()} within its 52-week range", round(price, 2),
                         [(lo52, lo52 + (hi52 - lo52) / 3, "lower third"),
                          (lo52 + (hi52 - lo52) / 3, lo52 + 2 * (hi52 - lo52) / 3, "middle"),
                          (lo52 + 2 * (hi52 - lo52) / 3, hi52, "upper third")], unit=fi.get("currency", ""))
               if lo52 and hi52 and hi52 > lo52 else None)
        return (
            f"{info.get('longName') or ticker.upper()} ({ticker.upper()}) — {info.get('quoteType', '')}\n"
            f"Price: {price:,.2f} {fi.get('currency', '')} ({chg:+.2f}% vs prev close {prev:,.2f})\n"
            f"Market cap: {_fmt_big(fi.get('marketCap'))} | Trailing P/E: {info.get('trailingPE', 'n/a')} | "
            f"Forward P/E: {info.get('forwardPE', 'n/a')}\n"
            f"Dividend yield: {f'{dy:.2f}%' if isinstance(dy, (int, float)) else 'n/a'} | "
            f"Beta: {info.get('beta', 'n/a')}\n"
            f"52-week range: {fi.get('yearLow', float('nan')):,.2f} – {fi.get('yearHigh', float('nan')):,.2f}\n"
            f"Sector/industry: {info.get('sector', 'n/a')} / {info.get('industry', 'n/a')}\n"
            f"Analyst consensus: {info.get('recommendationKey', 'n/a')} "
            f"(target mean {info.get('targetMeanPrice', 'n/a')})"
        ), art
    except Exception as exc:
        return tool_error("get_stock_quote", exc), None


@tool(response_format="content_and_artifact")
def analyze_price_trend(ticker: str, period: str = "1y") -> tuple[str, dict | None]:
    """Technical + risk analysis of price history: total return, CAGR, annualised
    volatility, Sharpe ratio, max drawdown, RSI(14), 20/50/200-day moving
    averages and trend classification.

    Args:
        ticker: Yahoo Finance symbol.
        period: 3mo, 6mo, 1y, 2y, 5y, 10y or max.
    """
    try:
        import yfinance as yf

        ticker, period = clean_ticker(ticker), clean_period(period)
        hist = yf.Ticker(ticker).history(period=period, auto_adjust=True)
        if hist.empty or len(hist) < 15:
            return f"Not enough price history for {ticker} over {period}.", None
        m = compute_indicators(hist["Close"])
    except Exception as exc:
        return tool_error("analyze_price_trend", exc), None
    rsi_note = "overbought (>70)" if m["rsi14"] > 70 else "oversold (<30)" if m["rsi14"] < 30 else "neutral"
    sma = " | ".join(f"SMA{k}: {v:,.2f}" for k, v in m["sma"].items() if v)
    return (
        f"{ticker.upper()} over {period} ({hist.index[0].date()} → {hist.index[-1].date()})\n"
        f"Last close: {m['last']:,.2f}\nTotal return: {m['total_return']:+.2%} | CAGR: {m['cagr']:+.2%}\n"
        f"Annualised volatility: {m['volatility']:.2%} | Sharpe (rf=0): {m['sharpe_rf0']:.2f}\n"
        f"Max drawdown: {m['max_drawdown']:.2%}\nRSI(14): {m['rsi14']:.1f} — {rsi_note}\n"
        f"{sma}\nTrend: {m['trend']}"
    ), viz.price_chart(ticker.upper(), hist["Close"])


@tool(response_format="content_and_artifact")
def compare_assets(tickers: list[str], period: str = "1y") -> tuple[str, dict | None]:
    """Compare several assets side by side (return, volatility, Sharpe, drawdown)
    and show their return correlations — useful for diversification questions.

    Args:
        tickers: 2-8 Yahoo Finance symbols, e.g. ["VOO", "QQQ", "BND", "GLD"].
        period: 6mo, 1y, 2y, 5y or 10y.
    """
    try:
        import yfinance as yf

        if not 2 <= len(tickers) <= 8:
            raise ValidationError("provide between 2 and 8 tickers")
        tickers, period = [clean_ticker(t) for t in tickers], clean_period(period)
        data = yf.download(tickers, period=period, auto_adjust=True, progress=False)["Close"]
        if isinstance(data, pd.Series):
            data = data.to_frame(tickers[0])
        rows = []
        for t in tickers:
            if t in data and data[t].dropna().size > 15:
                m = compute_indicators(data[t])
                rows.append(f"{t:<9} return {m['total_return']:+8.2%} | vol {m['volatility']:6.2%} | "
                            f"Sharpe {m['sharpe_rf0']:5.2f} | maxDD {m['max_drawdown']:7.2%}")
            else:
                rows.append(f"{t:<9} no data")
        corr = data.pct_change().corr().round(2)
    except Exception as exc:
        return tool_error("compare_assets", exc), None
    art = {"chart": "multi", "title": f"Comparison over {period}",
           "charts": [viz.growth_chart(data), viz.correlation_heatmap(corr)]}
    return (f"Comparison over {period}:\n" + "\n".join(rows) + "\n\nReturn correlation matrix:\n"
            + corr.to_string()), art


@tool
def get_market_news(ticker: str, limit: int = 6) -> str:
    """Latest news headlines for a ticker (Yahoo Finance) to explain recent moves.

    Args:
        ticker: Yahoo Finance symbol.
        limit: Number of headlines (1-10).
    """
    try:
        import yfinance as yf

        items = yf.Ticker(clean_ticker(ticker)).news or []
        limit = clamp_int(limit, 1, 10, "limit")
    except Exception as exc:
        return tool_error("get_market_news", exc)
    out = []
    for it in items[: max(1, min(int(limit), 10))]:
        c = it.get("content", it)  # newer yfinance nests under "content"
        url = (c.get("canonicalUrl") or {}).get("url") if isinstance(c.get("canonicalUrl"), dict) else c.get("link")
        provider = (c.get("provider") or {}).get("displayName") if isinstance(c.get("provider"), dict) else c.get("publisher")
        out.append(f"- {c.get('title')} ({provider}, {str(c.get('pubDate', ''))[:10]})\n"
                   f"  {truncate(c.get('summary', ''), 250)}\n  {url or ''}")
    return "\n".join(out) or f"No recent news for {ticker}."


@tool(response_format="content_and_artifact")
def investment_projection(initial: float, monthly_contribution: float, annual_return_pct: float,
                          years: int, inflation_pct: float = 2.5) -> tuple[str, dict | None]:
    """Project the future value of an investment plan with monthly compounding,
    including inflation-adjusted (today's money) value.

    Args:
        initial: Starting amount.
        monthly_contribution: Amount added each month.
        annual_return_pct: Expected annual return in percent, e.g. 7.
        years: Investment horizon in years.
        inflation_pct: Expected annual inflation in percent.
    """
    try:
        if initial < 0 or monthly_contribution < 0:
            raise ValidationError("amounts must be non-negative")
        if not -50 <= annual_return_pct <= 50 or not -10 <= inflation_pct <= 50:
            raise ValidationError("return/inflation percentages are outside a realistic range")
        years = clamp_int(years, 1, 100, "years")
        p = project_investment(initial, monthly_contribution, annual_return_pct, years, inflation_pct)
    except Exception as exc:
        return tool_error("investment_projection", exc), None
    return (
        f"Plan: {initial:,.0f} upfront + {monthly_contribution:,.0f}/month for {years} years at "
        f"{annual_return_pct}%/yr\nTotal contributed: {p['contributed']:,.0f}\n"
        f"Projected value: {p['future_value']:,.0f} (growth {p['growth']:,.0f})\n"
        f"In today's money ({inflation_pct}% inflation): {p['real_value']:,.0f}\n"
        f"Assumes a constant return; real markets fluctuate, so treat this as a scenario, not a forecast."
    ), viz.projection_chart(initial, monthly_contribution, annual_return_pct, years, inflation_pct,
                            project_investment)
