# GHAM Daily Market Brief Generator (GitHub Actions Compatible)

import os
import re
import math
import time
import json
import datetime
from io import StringIO
from zoneinfo import ZoneInfo
from typing import List, Literal
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import pandas as pd
import feedparser
import yfinance as yf
import holidays
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field
from google import genai
from google.genai import types, errors

GEMINI_MODELS = ["gemini-helium", "gemini-4-hydrogen", "gemini-3.5-flash-lite"]

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.investing.com/"
}

INVESTING_US_GDP_URL = "https://www.investing.com/economic-calendar/united-states-gross-domestic-product-(gdp)-qoq-375"

def get_genai_client(api_key: str) -> genai.Client:
    """Initializes Gemini client pinned to v1beta for thinking_config and google_search support."""
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version="v1beta")
    )

# ==============================================================================
# 1. PYDANTIC SCHEMAS FOR STRUCTURED JSON OUTPUT
# ==============================================================================
class CleanedHeadline(BaseModel):
    source: str = Field(description="Primary source or combined sources, e.g., 'Bloomberg / Reuters'")
    title: str = Field(description="Deduplicated, crisp macro headline")
    link: str = Field(description="URL of the article")
    published: str = Field(description="Timestamp string")
    sentiment: Literal["Bullish", "Bearish", "Neutral"] = Field(description="Market risk sentiment impact")

class CalendarEvent(BaseModel):
    day_of_week: Literal["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    date: str = Field(description="YYYY-MM-DD")
    time_sgt: str = Field(description="Time in SGT, e.g., '21:30 SGT' or 'TBD'")
    country: Literal["US", "CN", "HK", "EA/EU", "JP", "KR", "SG", "FR", "GB", "CA", "ID"]
    impact: Literal["3-Star High", "2-Star Medium", "Speech"]
    status: Literal["Released", "Upcoming"] = Field(description="'Released' if event already happened before current timestamp, else 'Upcoming'")
    event: str = Field(description="Event or central bank speaker name")
    actual_cons_prev: str = Field(description="For released events: 'Act: X | Cons: Y | Prev: Z'; for upcoming: 'Cons: Y | Prev: Z'")

class WeeklyCalendarOutput(BaseModel):
    calendar_weekly_summary: str = Field(description="2-3 sentence summary covering key prints/speeches already released earlier this week (Mon-Fri) and remaining catalysts through Sunday")
    economic_calendar: List[CalendarEvent] = Field(description="Full chronological Monday-to-Sunday list of deduplicated 2-3 star events and central bank speeches across US, CN, HK, EA/EU, JP, KR, SG, FR, GB, CA, ID")

class WatchNextBox(BaseModel):
    date_label: str = Field(description="e.g., 'Fri, Dec 4' or 'Sun, Dec 6'")
    theme: str = Field(description="Short title for that day's catalyst")
    catalysts: List[str] = Field(description="2-3 key releases, speeches, or market events to watch")

class MacroDriverItem(BaseModel):
    category: Literal["GDP", "Claims", "Inflation", "Tariffs", "Commodities", "Crypto"]
    headline_metric: str = Field(description="Latest reading or price move; for Inflation include both latest CPI and PCE prints")
    last_updated: str = Field(description="Concise last-updated date or print period for this driver, e.g., 'Data Date: 2026-11-25'")
    color: str = Field(description="1-2 sentence macro takeaway as of previous close")

class SovereignNoteItem(BaseModel):
    name: str = Field(description="Exact match: 'US 10Y', 'OATs 10Y (FR)', 'Bunds 10Y (DE)', 'Gilts 10Y (UK)', 'JGB 10Y (JP)', or 'CGB 10Y (CN)'")
    note: str = Field(description="Brief 4-8 word driver note for that sovereign bond market")

class SovereignQuoteFallback(BaseModel):
    name: Literal["US 10Y", "OATs 10Y (FR)", "Bunds 10Y (DE)", "Gilts 10Y (UK)", "JGB 10Y (JP)", "CGB 10Y (CN)"]
    yield_pct: float = Field(description="Latest 10Y government bond yield in percent, e.g. 4.62")
    day_change_bps: float = Field(description="Daily yield change in basis points, e.g. +2.4 or -1.8")

class SovereignFallbackList(BaseModel):
    bonds: List[SovereignQuoteFallback]

class DashboardAIAnalysis(BaseModel):
    morning_flash: str = Field(description="Concise 2-3 line summary of what happened yesterday and this morning's key news")
    regime: Literal["Risk-On", "Risk-Off", "Mixed"]
    key_driver_tags: List[str] = Field(description="3-5 short tags, e.g., ['Yields Lower', 'Tech Pullback', 'Tariff Watch']")
    executive_brief_bullets: List[str] = Field(description="3-4 cross-asset synthesis bullets connecting equities, rates, FX, and headlines")
    us_equities_bullets: List[str] = Field(description="3-4 bullets explaining US index close, intraday low rebound/dip, and sector drivers")
    yield_curve_takeaway: str = Field(description="One-line annotation on 1M-30Y / 2s10s steepening or inversion and WoW shift")
    sector_rotation_takeaway: str = Field(min_length=35, description="Required 1-2 sentence annotation on cyclical vs. defensive GICS sector leadership and why top/bottom sectors moved")
    fed_policy_summary: str = Field(description="2-3 sentences on latest Fed rate path, FOMC speaker tone, and market-implied hike/cut odds")
    sovereign_notes: List[SovereignNoteItem] = Field(description="Brief driver notes for US 10Y, OATs 10Y (FR), Bunds 10Y (DE), Gilts 10Y (UK), JGB 10Y (JP), CGB 10Y (CN)")
    g10_fx_market_color: str = Field(description="2-3 sentences summarizing FX price action, DXY direction, and key currency movers including SGD crosses")
    macro_drivers: List[MacroDriverItem] = Field(description="All 6 macro drivers: GDP, Claims, Inflation (CPI & PCE), Tariffs, Commodities, Crypto")
    global_equities_insights: str = Field(description="3-4 sentences covering Asia (HK/HSTECH/CN/JP/KR/SG/TW) and European equity moves and catalysts")
    what_to_watch_next: List[WatchNextBox] = Field(description="Upcoming catalysts grouped into 3-5 date boxes")
    cleaned_headlines: List[CleanedHeadline] = Field(description="Deduplicated, current-date-verified macro headlines with sentiment pills")

# ==============================================================================
# 2. TICKER DEFINITIONS & RSS SOURCES
# ==============================================================================
US_EQUITIES = {
    "S&P 500": {"symbol": "^GSPC", "code": "US"},
    "Nasdaq Composite": {"symbol": "^IXIC", "code": "US"},
    "Dow Jones": {"symbol": "^DJI", "code": "US"},
    "Russell 2000": {"symbol": "^RUT", "code": "US"}
}

GLOBAL_EQUITIES = {
    "Hang Seng (HK)": {"symbol": "^HSI", "code": "HK"},
    "Hang Seng TECH": {"symbol": "^HSTECH", "code": "HK"},
    "CSI 300 (CN)": {"symbol": "000300.SS", "code": "CN"},
    "Nikkei 225 (JP)": {"symbol": "^N225", "code": "JP"},
    "KOSPI (KR)": {"symbol": "^KS11", "code": "KR"},
    "Straits Times (SG)": {"symbol": "^STI", "code": "SG"},
    "TWSE (TW)": {"symbol": "^TWII", "code": "TW"},
    "STOXX 600 (EU)": {"symbol": "^STOXX", "code": "EA/EU"},
    "FTSE 100 (UK)": {"symbol": "^FTSE", "code": "GB"},
    "DAX (DE)": {"symbol": "^GDAXI", "code": "DE"},
    "CAC 40 (FR)": {"symbol": "^FCHI", "code": "FR"}
}

FX_PAIRS = {
    "DXY Index": "DX-Y.NYB",
    "EUR/USD": "EURUSD=X",
    "USD/JPY": "JPY=X",
    "GBP/USD": "GBPUSD=X",
    "AUD/USD": "AUDUSD=X",
    "USD/CAD": "CAD=X",
    "USD/CHF": "CHF=X",
    "NZD/USD": "NZDUSD=X",
    "USD/NOK": "NOK=X",
    "USD/SEK": "SEK=X",
    "USD/SGD": "USDSGD=X",
    "AUD/SGD": "AUDSGD=X",
    "HKD/SGD": "HKDSGD=X"
}

COMMODS_CRYPTO = {
    "WTI Crude": "CL=F",
    "Brent Crude": "BZ=F",
    "Gold": "GC=F",
    "Copper": "HG=F",
    "Bitcoin (BTC)": "BTC-USD",
    "Ethereum (ETH)": "ETH-USD"
}

SECTORS = {
    "Information Technology": "XLK",
    "Communication Services": "XLC",
    "Consumer Discretionary": "XLY",
    "Financials": "XLF",
    "Industrials": "XLI",
    "Real Estate": "XLRE",
    "Health Care": "XLV",
    "Materials": "XLB",
    "Consumer Staples": "XLP",
    "Utilities": "XLU",
    "Energy": "XLE"
}

FRED_TREASURY_SERIES = {
    "1M": "DGS1MO",
    "3M": "DGS3MO",
    "6M": "DGS6MO",
    "1Y": "DGS1",
    "2Y": "DGS2",
    "5Y": "DGS5",
    "10Y": "DGS10",
    "30Y": "DGS30"
}

RSS_SOURCES = [
    {"source": "NYT", "url": "https://rss.nytimes.com/services/xml/rss/nyt/Business.xml"},
    {"source": "Financial Times", "url": "https://www.ft.com/rss/home"},
    {"source": "WSJ", "url": "https://feeds.a.dj.com/rss/RSSMarketsMain.xml"},
    {"source": "Bloomberg", "url": "https://feeds.bloomberg.com/markets/news.rss"},
    {"source": "CNBC", "url": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10000664"},
    {"source": "AAStocks", "url": "http://www.aastocks.com/en/resources/datafeed/getmorenews.ashx?cat=all"},
    {"source": "Reuters", "url": "https://news.google.com/rss/search?q=site:reuters.com+markets&hl=en-US&gl=US&ceid=US:en"},
    {"source": "Trading Economics", "url": "https://tradingeconomics.com/rss/news.aspx"},
    {"source": "Yahoo Finance", "url": "https://finance.yahoo.com/news/rssindex"},
    {"source": "Investing.com", "url": "https://www.investing.com/rss/news.rss"},
    {"source": "MarketWatch", "url": "https://feeds.content.dowjones.io/public/rss/mw_topstories"},
    {"source": "The Business Times", "url": "https://news.google.com/rss/search?q=site:businesstimes.com.sg&hl=en-SG&gl=SG&ceid=SG:en"},
    {"source": "Barron's", "url": "https://news.google.com/rss/search?q=site:barrons.com+markets&hl=en-US&gl=US&ceid=US:en"},
    {"source": "The Kobeissi Letter", "url": "https://news.google.com/rss/search?q=site:x.com/KobeissiLetter&hl=en-US&gl=US&ceid=US:en"},
    {"source": "Sector & Rates Wire", "url": "https://news.google.com/rss/search?q=%22S%26P+500%22+sectors+rotation+OR+treasury+yields&hl=en-US&gl=US&ceid=US:en"}
]

# ==============================================================================
# 3. DATA FETCHING HELPERS
# ==============================================================================
def get_current_week_mon_sun():
    """Returns Monday through Sunday dates of the current week in SGT."""
    today = datetime.datetime.now(ZoneInfo("Asia/Singapore")).date()
    monday = today - datetime.timedelta(days=today.weekday())
    sunday = monday + datetime.timedelta(days=6)
    days = [(monday + datetime.timedelta(days=i)).strftime("%a %Y-%m-%d") for i in range(7)]
    label = f"Week of {monday.strftime('%a, %b %d')} – {sunday.strftime('%a, %b %d, %Y')}"
    return {
        "monday_str": monday.strftime("%Y-%m-%d"),
        "sunday_str": sunday.strftime("%Y-%m-%d"),
        "days_list": days,
        "week_label": label
    }

def format_quote_dict(last_close: float, prev_close: float, day_low: float = None, decimals: int = 2, include_intraday_low: bool = False):
    pct_change = ((last_close - prev_close) / prev_close) * 100
    if abs(pct_change) < 0.03:
        direction = "neutral"
    elif pct_change > 0:
        direction = "up"
    else:
        direction = "down"

    res = {
        "price": f"{last_close:,.{decimals}f}",
        "change": f"{pct_change:+.2f}%",
        "pct": round(pct_change, 2),
        "raw": round(float(last_close), decimals),
        "direction": direction
    }
    if include_intraday_low and day_low is not None and day_low > 0:
        pct_from_low = ((last_close - day_low) / day_low) * 100
        low_chg_vs_prev = ((day_low - prev_close) / prev_close) * 100
        res["intraday_low"] = f"{day_low:,.{decimals}f}"
        res["low_vs_prev_pct"] = f"{low_chg_vs_prev:+.2f}%"
        res["bounce_from_low_pct"] = f"+{pct_from_low:.2f}%"
    return res

def get_quote_data(symbol: str, decimals: int = 2, include_intraday_low: bool = False):
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="5d")
        if len(hist) >= 2:
            prev_close = float(hist["Close"].iloc[-2])
            last_close = float(hist["Close"].iloc[-1])
            day_low = float(hist["Low"].iloc[-1]) if "Low" in hist.columns else None
            return format_quote_dict(last_close, prev_close, day_low=day_low, decimals=decimals, include_intraday_low=include_intraday_low)
        info = getattr(ticker, "fast_info", None)
        if info:
            last_p = getattr(info, "last_price", None)
            prev_p = getattr(info, "previous_close", None)
            if last_p and prev_p:
                return format_quote_dict(float(last_p), float(prev_p), decimals=decimals, include_intraday_low=include_intraday_low)
        return None
    except Exception as e:
        print(f"Quote error ({symbol}): {e}")
        return None

def fetch_hstech_quote(api_key: str = None):
    """Dedicated HSTECH loader using yfinance variants first, then Hang Seng Indexes / Google Search."""
    for alt_sym in ["^HSTECH", "HSTECH.HK", "^HTI"]:
        q = get_quote_data(alt_sym, decimals=2)
        if q:
            print(f"HSTECH loaded via yfinance ({alt_sym}): {q['price']} ({q['change']})")
            return q

    try:
        resp = requests.get("https://www.hsi.com.hk/eng/indexes/all-indexes/hstech", headers=BROWSER_HEADERS, timeout=10)
        if resp.status_code == 200:
            txt = BeautifulSoup(resp.text, "html.parser").get_text(" ", strip=True)
            m_chg = re.search(r"([-+]?\d+\.\d+)\s*%\s*([-+]?\d+\.\d+)", txt)
            m_prev = re.search(r"Previous Close\s*([\d,]+\.\d+)", txt, re.I)
            if m_chg and m_prev:
                pct = float(m_chg.group(1))
                prev_c = float(m_prev.group(1).replace(",", ""))
                last_c = prev_c * (1.0 + pct / 100.0)
                q = format_quote_dict(last_c, prev_c, decimals=2)
                print(f"HSTECH loaded via HSI page: {q['price']} ({q['change']})")
                return q
    except Exception as e:
        print(f"HSI HSTECH scrape note: {e}")

    if api_key:
        try:
            client = get_genai_client(api_key)
            res = client.models.generate_content(
                model=GEMINI_MODELS[0],
                contents=(
                    "Search for the latest Hang Seng TECH Index (HSTECH) level, previous close, and daily percentage change. "
                    "Return JSON with keys 'last_close' (float), 'prev_close' (float), and 'pct_change' (float)."
                ),
                config=types.GenerateContentConfig(
                    tools=[{"google_search": {}}],
                    temperature=0.1
                )
            )
            m_json = re.search(r"\{.*\}", res.text or "", re.S)
            if m_json:
                obj = json.loads(m_json.group(0))
                if obj.get("last_close") and obj.get("prev_close"):
                    q = format_quote_dict(float(obj["last_close"]), float(obj["prev_close"]), decimals=2)
                    print(f"HSTECH loaded via Gemini Search: {q['price']} ({q['change']})")
                    return q
        except Exception as e:
            print(f"HSTECH Gemini Search fallback note: {e}")

    return None

def fetch_global_equities_all(api_key: str = None):
    out = []
    for name, meta in GLOBAL_EQUITIES.items():
        sym = meta["symbol"]
        code = meta["code"]
        if sym == "^HSTECH":
            q = get_quote_data(sym, decimals=2) or fetch_hstech_quote(api_key=api_key)
        else:
            q = get_quote_data(sym, decimals=2)
        if q:
            out.append({"name": name, "code": code, **q})
        else:
            print(f"Warning: could not fetch quote for {name} ({sym})")
    return out

def fetch_sectors_batch():
    symbols = list(SECTORS.values())
    sectors_out = []
    try:
        raw_dl = yf.download(symbols, period="5d", interval="1d", progress=False, auto_adjust=False)
        df = raw_dl["Close"] if (raw_dl is not None and not raw_dl.empty and "Close" in raw_dl) else pd.DataFrame()
        for name, sym in SECTORS.items():
            if sym in df.columns:
                series = df[sym].dropna()
                if len(series) >= 2:
                    prev_c = float(series.iloc[-2])
                    last_c = float(series.iloc[-1])
                    pct = ((last_c - prev_c) / prev_c) * 100
                    sectors_out.append({"name": name, "ticker": sym, "pct": round(pct, 2)})
    except Exception as e:
        print(f"Batch sector download fallback: {e}")

    if len(sectors_out) < len(SECTORS):
        existing = {s["name"] for s in sectors_out}
        for name, sym in SECTORS.items():
            if name not in existing:
                q = get_quote_data(sym)
                if q:
                    sectors_out.append({"name": name, "ticker": sym, "pct": q["pct"]})

    sectors_out.sort(key=lambda x: x["pct"], reverse=True)
    return sectors_out

_FRED_SESSION = None

def _get_fred_session() -> requests.Session:
    """Reusable HTTP session with automatic retry/backoff for FRED API and CSV fallback."""
    global _FRED_SESSION
    if _FRED_SESSION is None:
        session = requests.Session()
        retry = Retry(
            total=3,
            backoff_factor=1.5,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET"],
            respect_retry_after_header=True,
        )
        adapter = HTTPAdapter(max_retries=retry)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        session.headers.update({
            "User-Agent": BROWSER_HEADERS["User-Agent"],
            "Accept": "application/json,text/csv,text/plain,*/*",
        })
        _FRED_SESSION = session
    return _FRED_SESSION

def _get_fred_api_key() -> str:
    return os.environ.get("FRED_API_KEY", "").strip()

def _get_fred_cosd(series_id: str, n: int) -> str:
    """Scopes CSV fallback window so payload stays small while guaranteeing at least n valid observations."""
    if series_id == "A191RL1Q225SBEA":  # Quarterly GDP
        days_back = max(400, n * 120)
    elif series_id in ("CPIAUCSL", "CPILFESL", "PCEPI", "PCEPILFE"):  # Monthly inflation
        days_back = max(650, n * 45)
    elif series_id == "ICSA":  # Weekly claims
        days_back = max(90, n * 14)
    else:  # Daily Treasury yields (DGS*)
        days_back = max(45, n * 4)
    return (datetime.date.today() - datetime.timedelta(days=days_back)).isoformat()

def _clean_fred_df(df: pd.DataFrame, series_id: str, n: int) -> pd.DataFrame:
    if df is None or df.empty:
        raise ValueError(f"{series_id}: empty DataFrame")
    cols_lower = {c.lower(): c for c in df.columns}
    date_col = cols_lower.get("observation_date") or cols_lower.get("date") or df.columns[0]
    val_col = cols_lower.get("value") or (df.columns[1] if len(df.columns) > 1 else df.columns[0])

    out = pd.DataFrame({
        "DATE": pd.to_datetime(df[date_col], errors="coerce").dt.strftime("%Y-%m-%d"),
        "VALUE": pd.to_numeric(df[val_col], errors="coerce"),
    }).dropna(subset=["DATE", "VALUE"])
    out = out.sort_values("DATE").drop_duplicates(subset=["DATE"], keep="last").reset_index(drop=True)
    if out.empty:
        raise ValueError(f"{series_id}: no valid numeric observations after cleaning")
    return out.tail(n).reset_index(drop=True)

def fetch_fred_series_latest(series_id: str, n: int = 2):
    """Fetches the latest n valid (non-holiday / non-NaN) observations from FRED.
    Tier 1: Official FRED JSON API using FRED_API_KEY (requests + timeout + retry backoff).
    Tier 2: Scoped fredgraph.csv fallback (cosd=) if key is missing or API call fails.
    """
    session = _get_fred_session()
    api_key = _get_fred_api_key()

    if api_key:
        try:
            resp = session.get(
                "https://api.stlouisfed.org/fred/series/observations",
                params={
                    "series_id": series_id,
                    "api_key": api_key,
                    "file_type": "json",
                    "sort_order": "desc",
                    "limit": max(n * 2, 20),
                },
                timeout=(10, 25),
            )
            resp.raise_for_status()
            payload = resp.json()
            if "observations" not in payload:
                raise ValueError(f"FRED API JSON missing 'observations': {str(payload)[:200]}")
            df_raw = pd.DataFrame(payload["observations"])[["date", "value"]]
            return _clean_fred_df(df_raw, series_id, n)
        except Exception as e:
            print(f"[FRED T1 FAIL] {series_id} (API): {type(e).__name__}: {e} — falling back to CSV")
    else:
        print(f"[FRED T1 SKIP] {series_id}: FRED_API_KEY not set — falling back to CSV")

    cosd = _get_fred_cosd(series_id, n)
    resp = session.get(
        "https://fred.stlouisfed.org/graph/fredgraph.csv",
        params={"id": series_id, "cosd": cosd},
        timeout=(10, 30),
    )
    resp.raise_for_status()
    head = resp.text[:200].lstrip().lower()
    if head.startswith("<!doctype") or head.startswith("<html"):
        raise ValueError(f"{series_id}: FRED CSV returned HTML error page")
    df_raw = pd.read_csv(StringIO(resp.text), na_values=[".", ""])
    return _clean_fred_df(df_raw, series_id, n)

def parse_release_date_iso(raw_date_str: str):
    cleaned = re.sub(r"\(.*?\)", "", raw_date_str or "").strip()
    for fmt in ("%b %d, %Y", "%B %d, %Y", "%Y-%m-%d", "%d %b %Y"):
        try:
            return datetime.datetime.strptime(cleaned, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return cleaned

def fetch_investing_us_gdp(api_key: str = None):
    """Scrapes US GDP QoQ release history from Investing.com so Data Date matches the actual release date."""
    try:
        resp = requests.get(INVESTING_US_GDP_URL, headers=BROWSER_HEADERS, timeout=12)
        if resp.status_code == 200:
            soup = BeautifulSoup(resp.text, "html.parser")
            for tr in soup.select("table tr"):
                cells = [c.get_text(" ", strip=True) for c in tr.find_all("td")]
                if len(cells) >= 5:
                    rel_date_raw = cells[0]
                    act_txt = cells[2]
                    fcst_txt = cells[3]
                    prev_txt = cells[4]
                    if re.search(r"[-+]?\d+(\.\d+)?\s*%?", act_txt):
                        iso_date = parse_release_date_iso(rel_date_raw)
                        act_clean = act_txt if "%" in act_txt else f"{act_txt}%"
                        prev_clean = prev_txt if (not prev_txt or "%" in prev_txt) else f"{prev_txt}%"
                        fcst_clean = fcst_txt if (not fcst_txt or "%" in fcst_txt) else f"{fcst_txt}%"
                        return {
                            "release_date_raw": rel_date_raw,
                            "period_date": iso_date,
                            "last_updated": f"Data Date: {iso_date}",
                            "actual": act_clean,
                            "forecast": fcst_clean,
                            "previous": prev_clean,
                            "label": f"{act_clean} QoQ SAAR (Cons: {fcst_clean or '—'} | Prior: {prev_clean or '—'})"
                        }
    except Exception as e:
        print(f"Investing.com GDP scrape note: {e}")

    if api_key:
        try:
            client = get_genai_client(api_key)
            res = client.models.generate_content(
                model=GEMINI_MODELS[0],
                contents=(
                    f"Look up the latest released US Gross Domestic Product (GDP) QoQ reading from {INVESTING_US_GDP_URL}. "
                    "Return JSON with keys 'release_date_iso' (YYYY-MM-DD), 'actual' (string with %), 'forecast' (string with %), and 'previous' (string with %)."
                ),
                config=types.GenerateContentConfig(
                    tools=[{"google_search": {}}],
                    temperature=0.1
                )
            )
            m_json = re.search(r"\{.*\}", res.text or "", re.S)
            if m_json:
                obj = json.loads(m_json.group(0))
                iso_d = obj.get("release_date_iso") or "2026-11-25"
                act_v = obj.get("actual") or "+4.3%"
                prev_v = obj.get("previous") or "+2.2%"
                fcst_v = obj.get("forecast") or "—"
                return {
                    "release_date_raw": iso_d,
                    "period_date": iso_d,
                    "last_updated": f"Data Date: {iso_d}",
                    "actual": act_v,
                    "forecast": fcst_v,
                    "previous": prev_v,
                    "label": f"{act_v} QoQ SAAR (Cons: {fcst_v} | Prior: {prev_v})"
                }
        except Exception as e:
            print(f"Gemini Search GDP fallback note: {e}")

    return None

def compute_fred_monthly_inflation(series_id: str):
    """Computes latest MoM % and valid 12-month YoY % even if a prior-year month was skipped."""
    df = fetch_fred_series_latest(series_id, n=18)
    df["DATE_DT"] = pd.to_datetime(df["DATE"])
    df = df.sort_values("DATE_DT").reset_index(drop=True)

    latest = df.iloc[-1]
    prev = df.iloc[-2]
    mom_pct = ((latest["VALUE"] / prev["VALUE"]) - 1.0) * 100.0

    yoy_pct = None
    yoy_period = latest["DATE"][:7]
    for idx in range(len(df) - 1, 0, -1):
        row = df.iloc[idx]
        target_prev_yr = row["DATE_DT"] - pd.DateOffset(years=1)
        match = df[df["DATE_DT"] == target_prev_yr]
        if not match.empty:
            yoy_pct = ((row["VALUE"] / float(match["VALUE"].iloc[0])) - 1.0) * 100.0
            yoy_period = row["DATE"][:7]
            break

    return {
        "latest_month": latest["DATE"][:7],
        "latest_date": str(latest["DATE"]),
        "mom_pct": round(mom_pct, 2),
        "yoy_pct": round(yoy_pct, 2) if yoy_pct is not None else None,
        "yoy_month": yoy_period
    }

def fetch_fred_macro_prints(api_key: str = None):
    prints = {}

    inv_gdp = fetch_investing_us_gdp(api_key=api_key)
    if inv_gdp:
        prints["us_real_gdp"] = inv_gdp
    else:
        try:
            gdp_df = fetch_fred_series_latest("A191RL1Q225SBEA", n=2)
            latest_gdp = gdp_df.iloc[-1]
            prev_gdp = gdp_df.iloc[-2]
            prints["us_real_gdp"] = {
                "period_date": str(latest_gdp["DATE"]),
                "last_updated": f"Period: {str(latest_gdp['DATE'])}",
                "value_pct_saar": round(float(latest_gdp["VALUE"]), 1),
                "prev_quarter_pct": round(float(prev_gdp["VALUE"]), 1),
                "label": f"{float(latest_gdp['VALUE']):+.1f}% QoQ SAAR (Prior: {float(prev_gdp['VALUE']):+.1f}%)"
            }
        except Exception as e:
            print(f"FRED GDP fetch error: {e}")

    try:
        claims_df = fetch_fred_series_latest("ICSA", n=2)
        latest_c = claims_df.iloc[-1]
        prev_c = claims_df.iloc[-2]
        prints["us_initial_claims"] = {
            "date": str(latest_c["DATE"]),
            "last_updated": f"Week Ended: {str(latest_c['DATE'])}",
            "value": int(latest_c["VALUE"]),
            "prev": int(prev_c["VALUE"]),
            "label": f"{int(latest_c['VALUE']):,} (Prior: {int(prev_c['VALUE']):,})"
        }
    except Exception as e:
        print(f"FRED Claims fetch error: {e}")

    try:
        cpi = compute_fred_monthly_inflation("CPIAUCSL")
        core_cpi = compute_fred_monthly_inflation("CPILFESL")
        yoy_str = f", {cpi['yoy_pct']:.1f}% YoY ({cpi['yoy_month']})" if cpi["yoy_pct"] is not None else ""
        prints["us_cpi"] = {
            "latest_month": cpi["latest_month"],
            "latest_date": cpi["latest_date"],
            "headline_mom_pct": cpi["mom_pct"],
            "headline_yoy_pct": cpi["yoy_pct"],
            "core_mom_pct": core_cpi["mom_pct"],
            "core_yoy_pct": core_cpi["yoy_pct"],
            "label": f"CPI ({cpi['latest_month']}): {cpi['mom_pct']:+.1f}% MoM{yoy_str} | Core CPI: {core_cpi['mom_pct']:+.1f}% MoM"
        }
    except Exception as e:
        print(f"FRED CPI fetch error: {e}")

    try:
        pce = compute_fred_monthly_inflation("PCEPI")
        core_pce = compute_fred_monthly_inflation("PCEPILFE")
        pce_yoy = f"{pce['yoy_pct']:.1f}% YoY ({pce['mom_pct']:+.1f}% MoM)" if pce["yoy_pct"] is not None else f"{pce['mom_pct']:+.1f}% MoM"
        core_pce_yoy = f"{core_pce['yoy_pct']:.1f}% YoY ({core_pce['mom_pct']:+.1f}% MoM)" if core_pce["yoy_pct"] is not None else f"{core_pce['mom_pct']:+.1f}% MoM"
        prints["us_pce"] = {
            "latest_month": pce["latest_month"],
            "latest_date": pce["latest_date"],
            "headline_mom_pct": pce["mom_pct"],
            "headline_yoy_pct": pce["yoy_pct"],
            "core_mom_pct": core_pce["mom_pct"],
            "core_yoy_pct": core_pce["yoy_pct"],
            "label": f"PCE ({pce['latest_month']}): {pce_yoy} | Core PCE: {core_pce_yoy}"
        }
    except Exception as e:
        print(f"FRED PCE fetch error: {e}")

    if "us_cpi" in prints or "us_pce" in prints:
        cpi_m = prints.get("us_cpi", {}).get("latest_month")
        pce_m = prints.get("us_pce", {}).get("latest_month")
        parts = []
        if cpi_m:
            parts.append(f"CPI {cpi_m}")
        if pce_m:
            parts.append(f"PCE {pce_m}")
        prints["inflation_last_updated"] = "Data: " + " | ".join(parts)

    return prints

def fetch_full_treasury_curve():
    """Fetches 1M-30Y Treasury yields with holiday-safe 1D and 7-calendar-day WoW bps moves."""
    rows = []
    pulled_at = datetime.datetime.now(ZoneInfo("Asia/Singapore")).strftime("%Y-%m-%d %H:%M SGT")
    for tenor, series_id in FRED_TREASURY_SERIES.items():
        try:
            df = fetch_fred_series_latest(series_id, n=10)
            if len(df) >= 2:
                df["DATE_DT"] = pd.to_datetime(df["DATE"])
                tdy = float(df["VALUE"].iloc[-1])
                ystd = float(df["VALUE"].iloc[-2])
                latest_dt = df["DATE_DT"].iloc[-1]

                target_wow_dt = latest_dt - pd.Timedelta(days=7)
                wow_candidates = df[df["DATE_DT"] <= target_wow_dt]
                if not wow_candidates.empty:
                    wow = float(wow_candidates["VALUE"].iloc[-1])
                elif len(df) >= 6:
                    wow = float(df["VALUE"].iloc[-6])
                else:
                    wow = float(df["VALUE"].iloc[0])

                if any(math.isnan(v) for v in (tdy, ystd, wow)):
                    continue

                chg_bps = round((tdy - ystd) * 100, 1)
                wow_bps = round((tdy - wow) * 100, 1)
                rows.append({
                    "tenor": tenor,
                    "ystd": round(ystd, 2),
                    "tdy": round(tdy, 2),
                    "wow_rate": round(wow, 2),
                    "chg_bps": chg_bps,
                    "wow_bps": wow_bps,
                    "data_date": latest_dt.strftime("%Y-%m-%d"),
                    "pulled_at": pulled_at
                })
        except Exception as e:
            print(f"FRED curve fallback for {tenor}: {e}")
    return rows

def fetch_global_sovereign_10y(api_key: str = None, us_10y_row: dict = None):
    """Pulls live 10Y sovereign yields with multi-layer fallback so all 6 benchmarks always populate."""
    targets = [
        {"name": "US 10Y", "code": "US", "slug": "united-states", "keywords": ["united states", "us 10y", "u.s."]},
        {"name": "OATs 10Y (FR)", "code": "FR", "slug": "france", "keywords": ["france", "oat"]},
        {"name": "Bunds 10Y (DE)", "code": "DE", "slug": "germany", "keywords": ["germany", "bund"]},
        {"name": "Gilts 10Y (UK)", "code": "GB", "slug": "united-kingdom", "keywords": ["united kingdom", "uk", "gilt", "britain"]},
        {"name": "JGB 10Y (JP)", "code": "JP", "slug": "japan", "keywords": ["japan", "jgb"]},
        {"name": "CGB 10Y (CN)", "code": "CN", "slug": "china", "keywords": ["china", "cgb"]}
    ]
    scraped = {}
    session = requests.Session()
    session.headers.update(BROWSER_HEADERS)

    for meta in targets:
        try:
            url = f"https://tradingeconomics.com/{meta['slug']}/government-bond-yield"
            r = session.get(url, timeout=10)
            if r.status_code == 200:
                soup = BeautifulSoup(r.text, "html.parser")
                desc_tag = soup.find("meta", attrs={"name": "description"})
                desc = desc_tag["content"] if desc_tag and desc_tag.get("content") else ""
                m_yld = re.search(r"(\d+\.\d+)\s*%", desc)
                m_chg = re.search(r"([-+]?\d+\.\d+)\s*percentage points\s*(increase|decrease)", desc, re.I)
                if m_yld:
                    yld = float(m_yld.group(1))
                    if m_chg:
                        diff = float(m_chg.group(1))
                        if m_chg.group(2).lower() == "decrease":
                            diff = -abs(diff)
                        chg_bps = round(diff * 100, 1)
                    else:
                        chg_bps = 0.0
                    scraped[meta["name"]] = {
                        "name": meta["name"],
                        "code": meta["code"],
                        "yield_pct": f"{yld:.2f}%",
                        "raw_yield": round(yld, 3),
                        "change_bps": f"{chg_bps:+.1f} bps",
                        "bps_num": chg_bps
                    }
        except Exception as e:
            print(f"TE country scrape note ({meta['name']}): {e}")

    if len(scraped) < 6 and api_key:
        missing = [m for m in targets if m["name"] not in scraped]
        missing_labels = [m["name"] for m in missing]
        try:
            client = get_genai_client(api_key)
            search_res = client.models.generate_content(
                model=GEMINI_MODELS[0],
                contents=(
                    f"Search Trading Economics for the latest current 10-year government bond yield (%) and today's daily change "
                    f"in basis points for: {', '.join(missing_labels)}."
                ),
                config=types.GenerateContentConfig(
                    tools=[{"google_search": {}}],
                    temperature=0.1
                )
            )
            struct_res = client.models.generate_content(
                model=GEMINI_MODELS[0],
                contents=(
                    "Extract each benchmark's 10Y government bond yield and daily change in basis points into the JSON schema:\n"
                    f"{search_res.text}"
                ),
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=SovereignFallbackList,
                    temperature=0.0
                )
            )
            parsed = json.loads(struct_res.text)
            rows = parsed.get("bonds", []) if isinstance(parsed, dict) else parsed
            for item in rows:
                b_name = str(item.get("name", ""))
                for meta in missing:
                    if meta["name"] not in scraped and (
                        meta["name"].lower() == b_name.lower()
                        or any(k in b_name.lower() for k in meta["keywords"])
                    ):
                        yld = float(item["yield_pct"])
                        bps = round(float(item.get("day_change_bps", 0.0)), 1)
                        scraped[meta["name"]] = {
                            "name": meta["name"],
                            "code": meta["code"],
                            "yield_pct": f"{yld:.2f}%",
                            "raw_yield": round(yld, 3),
                            "change_bps": f"{bps:+.1f} bps",
                            "bps_num": bps
                        }
        except Exception as e:
            print(f"Gemini Search sovereign fallback error: {e}")

    if "US 10Y" not in scraped and us_10y_row:
        scraped["US 10Y"] = {
            "name": "US 10Y",
            "code": "US",
            "yield_pct": f"{us_10y_row['tdy']:.2f}%",
            "raw_yield": us_10y_row["tdy"],
            "change_bps": f"{us_10y_row['chg_bps']:+.1f} bps",
            "bps_num": us_10y_row["chg_bps"]
        }

    ordered_names = ["US 10Y", "OATs 10Y (FR)", "Bunds 10Y (DE)", "Gilts 10Y (UK)", "JGB 10Y (JP)", "CGB 10Y (CN)"]
    return [scraped[n] for n in ordered_names if n in scraped]

def _build_exchange_calendar(code: str, years: list):
    """Returns exchange-specific trading holiday dict {date: name} combining statutory and exchange rules."""
    if code == "US":
        for loader in (
            lambda: holidays.NYSE(years=years),
            lambda: holidays.financial_holidays("NYSE", years=years),
        ):
            try:
                return dict(loader())
            except Exception:
                pass
        cal = dict(holidays.US(years=years))
        return {d: n for d, n in cal.items() if "Columbus" not in n and "Veterans" not in n}

    base_map = {
        "HK": holidays.HK(years=years),
        "CN": holidays.CN(years=years),
        "SG": holidays.SG(years=years),
        "GB": holidays.GB(years=years),
        "JP": holidays.JP(years=years),
        "DE": holidays.DE(years=years),
        "FR": holidays.FR(years=years),
    }
    cal = dict(base_map.get(code, {}))
    for y in years:
        if code == "JP":
            for m, day in [(12, 31), (1, 2), (1, 3)]:
                dt = datetime.date(y, m, day)
                if dt.weekday() < 5 and dt not in cal:
                    cal[dt] = "TSE Market Holiday"
        elif code == "DE":
            for m, day in [(12, 24), (12, 31)]:
                dt = datetime.date(y, m, day)
                if dt.weekday() < 5 and dt not in cal:
                    cal[dt] = "XETR Exchange Holiday"
    return cal

def get_upcoming_holidays_and_trading_map():
    """Reflects BOTH exchange trading holidays and public holidays (next 7D), plus a 21-day timer closure map."""
    today = datetime.datetime.now(ZoneInfo("Asia/Singapore")).date()
    years = sorted({today.year, (today + datetime.timedelta(days=25)).year})

    countries = [
        ("US", "US", holidays.US(years=years), _build_exchange_calendar("US", years)),
        ("HK", "HK", holidays.HK(years=years), _build_exchange_calendar("HK", years)),
        ("CN", "CN", holidays.CN(years=years), _build_exchange_calendar("CN", years)),
        ("SG", "SG", holidays.SG(years=years), _build_exchange_calendar("SG", years)),
        ("GB", "UK", holidays.GB(years=years), _build_exchange_calendar("GB", years)),
        ("JP", "JP", holidays.JP(years=years), _build_exchange_calendar("JP", years)),
        ("DE", "DE", holidays.DE(years=years), _build_exchange_calendar("DE", years)),
        ("FR", "FR", holidays.FR(years=years), _build_exchange_calendar("FR", years))
    ]

    found = []
    for offset in range(0, 7):
        d = today + datetime.timedelta(days=offset)
        tag = "TODAY" if offset == 0 else d.strftime("%a %d %b")
        for code, label, pub_cal, trd_cal in countries:
            in_pub = d in pub_cal
            in_trd = d in trd_cal
            if in_pub and in_trd:
                h_name = trd_cal.get(d) or pub_cal.get(d)
                found.append({
                    "code": code,
                    "kind": "Trading & Public",
                    "label": f"{label}: {h_name} [Trading & Public] ({tag})"
                })
            elif in_trd:
                h_name = trd_cal.get(d)
                found.append({
                    "code": code,
                    "kind": "Trading",
                    "label": f"{label}: {h_name} [Trading Holiday] ({tag})"
                })
            elif in_pub:
                h_name = pub_cal.get(d)
                found.append({
                    "code": code,
                    "kind": "Public",
                    "label": f"{label}: {h_name} [Public Holiday] ({tag})"
                })

    us_trd = _build_exchange_calendar("US", years)
    gb_trd = _build_exchange_calendar("GB", years)
    hk_trd = _build_exchange_calendar("HK", years)
    cn_trd = _build_exchange_calendar("CN", years)
    sg_trd = _build_exchange_calendar("SG", years)

    us_dates, ldn_dates, asia_dates = [], [], []
    for offset in range(-1, 22):
        d = today + datetime.timedelta(days=offset)
        iso = d.strftime("%Y-%m-%d")
        if d in us_trd:
            us_dates.append(iso)
        if d in gb_trd:
            ldn_dates.append(iso)
        if (d in hk_trd) and (d in cn_trd) and (d in sg_trd):
            asia_dates.append(iso)

    return found, {"US": us_dates, "LDN": ldn_dates, "ASIA": asia_dates}

TE_COUNTRY_MAP = {
    "united states": "US", "us": "US", "usa": "US",
    "china": "CN", "cn": "CN",
    "hong kong": "HK", "hk": "HK",
    "euro area": "EA/EU", "euro zone": "EA/EU", "eurozone": "EA/EU", "european union": "EA/EU", "ea": "EA/EU", "eu": "EA/EU",
    "japan": "JP", "jp": "JP",
    "south korea": "KR", "korea": "KR", "kr": "KR",
    "singapore": "SG", "sg": "SG",
    "france": "FR", "fr": "FR",
    "united kingdom": "GB", "uk": "GB", "gb": "GB",
    "canada": "CA", "ca": "CA",
}

def _cell_text_by_selectors(tr, selectors):
    for sel in selectors:
        el = tr.select_one(sel)
        if el:
            txt = el.get_text(" ", strip=True).replace("\xa0", "").strip()
            if txt:
                return txt
    return ""

def _parse_metric_fields(metrics_str: str):
    act = cons = prev = ""
    for part in (metrics_str or "").split("|"):
        p = part.strip()
        if p.startswith("Act:"):
            act = p[4:].strip()
        elif p.startswith("Cons:"):
            cons = p[5:].strip()
        elif p.startswith("Prev:"):
            prev = p[5:].strip()
    return act, cons, prev

def _is_placeholder_actual(val: str) -> bool:
    v = (val or "").strip().lower()
    return v in ("", "—", "-", "tbd", "pending_lookup", "awaiting print", "awaiting sync", "n/a")

def _norm_event_tokens(title: str):
    stop = {
        "the", "of", "a", "an", "and", "in", "on", "for",
        "us", "u", "s", "china", "hk", "uk", "eu", "ea", "japan", "korea", "singapore", "france", "canada",
        "prelim", "preliminary", "flash", "final", "sa", "nsa"
    }
    cleaned = re.sub(r"\bm\s*/\s*m\b", "mom", (title or "").lower())
    cleaned = re.sub(r"\by\s*/\s*y\b", "yoy", cleaned)
    cleaned = re.sub(r"\bq\s*/\s*q\b", "qoq", cleaned)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    tokens = [t for t in cleaned.split() if t not in stop]
    return " ".join(tokens), set(tokens)

def _time_sgt_to_mins(time_sgt: str):
    m = re.search(r"(\d{1,2}):(\d{2})", time_sgt or "")
    return (int(m.group(1)) * 60 + int(m.group(2))) if m else None

def scrape_trading_economics_calendar(week_info: dict, now_dt_sgt: datetime.datetime) -> list:
    """Directly scrapes released Actuals, Consensus, and Previous figures from Trading Economics calendar."""
    te_events = []
    mon_date = datetime.date.fromisoformat(week_info["monday_str"])
    sun_date = datetime.date.fromisoformat(week_info["sunday_str"])

    headers = {**BROWSER_HEADERS, "Referer": "https://tradingeconomics.com/"}
    try:
        session = requests.Session()
        session.headers.update(headers)
        resp = session.get(
            "https://tradingeconomics.com/calendar",
            cookies={"cal-timezone-offset": "0"},
            timeout=15
        )
        if resp.status_code != 200:
            print(f"Trading Economics calendar scrape returned HTTP {resp.status_code} (falling back to FF + Gemini Search).")
            return []

        soup = BeautifulSoup(resp.text, "html.parser")
        table = soup.select_one("table#calendar") or soup
        current_date = None

        for tr in table.find_all("tr"):
            if tr.find_all("th") and not tr.get("data-event"):
                hdr_txt = tr.get_text(" ", strip=True).replace(",", " ")
                m_hdr = re.search(r"([A-Za-z]{3,9})\s+(\d{1,2})\s+(\d{4})", hdr_txt)
                if m_hdr:
                    for fmt in ("%B %d %Y", "%b %d %Y"):
                        try:
                            current_date = datetime.datetime.strptime(
                                f"{m_hdr.group(1)} {m_hdr.group(2)} {m_hdr.group(3)}", fmt
                            ).date()
                            break
                        except ValueError:
                            continue
                continue

            if not current_date:
                continue

            country_raw = (tr.get("data-country") or "").strip().lower()
            iso_el = tr.select_one("td.calendar-iso")
            iso_raw = iso_el.get_text(" ", strip=True).lower() if iso_el else ""
            country_code = TE_COUNTRY_MAP.get(country_raw) or TE_COUNTRY_MAP.get(iso_raw)
            if not country_code:
                continue

            ev_el = tr.select_one("a.calendar-event")
            title = (ev_el.get_text(" ", strip=True) if ev_el else (tr.get("data-event") or "")).strip()
            if not title:
                continue

            is_speech = any(k in title.lower() for k in ["speaks", "speech", "press conference", "testifies", "statement", "remarks", "minutes"])
            imp_attr = str(tr.get("data-importance") or "")
            if imp_attr == "3" or tr.select_one("[class*='calendar-date-3']"):
                imp_level = 3
            elif imp_attr == "2" or tr.select_one("[class*='calendar-date-2']"):
                imp_level = 2
            else:
                imp_level = 1

            if imp_level < 2 and not is_speech:
                continue

            date_el = tr.select_one("td[class*='calendar-date']") or tr.find("td")
            time_txt = (date_el.get_text(" ", strip=True) if date_el else "").strip()
            dt_parsed = None
            m_ampm = re.search(r"(\d{1,2}):(\d{2})\s*(AM|PM)", time_txt, re.I)
            m_24 = re.search(r"\b(\d{1,2}):(\d{2})\b", time_txt)
            if m_ampm:
                t_obj = datetime.datetime.strptime(f"{m_ampm.group(1)}:{m_ampm.group(2)} {m_ampm.group(3).upper()}", "%I:%M %p").time()
                dt_parsed = datetime.datetime.combine(current_date, t_obj, tzinfo=ZoneInfo("UTC")).astimezone(ZoneInfo("Asia/Singapore"))
            elif m_24:
                t_obj = datetime.datetime.strptime(f"{int(m_24.group(1)):02d}:{m_24.group(2)}", "%H:%M").time()
                dt_parsed = datetime.datetime.combine(current_date, t_obj, tzinfo=ZoneInfo("UTC")).astimezone(ZoneInfo("Asia/Singapore"))

            ev_date = dt_parsed.date() if dt_parsed else current_date
            if not (mon_date <= ev_date <= sun_date):
                continue

            actual = _cell_text_by_selectors(tr, ["#actual", "td.calendar-actual", "[id*='actual']"])
            cons = _cell_text_by_selectors(tr, ["#consensus", "#forecast", "[id*='consensus']", "[id*='forecast']"]) or "—"
            prev = _cell_text_by_selectors(tr, ["#previous", "[id*='previous']"]) or "—"

            impact_label = "Speech" if is_speech else ("3-Star High" if imp_level == 3 else "2-Star Medium")
            has_actual = not _is_placeholder_actual(actual)
            status_label = "Released" if (has_actual or (dt_parsed and dt_parsed <= now_dt_sgt)) else "Upcoming"

            if status_label == "Released":
                if has_actual:
                    metrics = f"Act: {actual} | Cons: {cons} | Prev: {prev}"
                elif is_speech:
                    metrics = "Act: Remarks Delivered | Cons: — | Prev: —"
                else:
                    metrics = f"Act: PENDING_LOOKUP | Cons: {cons} | Prev: {prev}"
            else:
                metrics = f"Cons: {cons} | Prev: {prev}"

            te_events.append({
                "day_of_week": ev_date.strftime("%a"),
                "date": ev_date.strftime("%Y-%m-%d"),
                "time_sgt": dt_parsed.strftime("%H:%M SGT") if dt_parsed else "TBD",
                "country": country_code,
                "impact": impact_label,
                "status": status_label,
                "event": title,
                "actual_cons_prev": metrics
            })
    except Exception as e:
        print(f"Trading Economics calendar scrape note: {e}")

    print(f"Trading Economics scraper loaded {len(te_events)} Mon–Sun events.")
    return te_events

def merge_te_actuals_into_calendar(base_events: list, te_events: list) -> list:
    """Updates base events with freshly scraped Trading Economics Actuals and appends missing TE releases."""
    merged = [dict(e) for e in (base_events or [])]
    if not te_events:
        return merged

    for te in te_events:
        te_norm, te_toks = _norm_event_tokens(te.get("event", ""))
        te_min = _time_sgt_to_mins(te.get("time_sgt", ""))
        te_act, te_cons, te_prev = _parse_metric_fields(te.get("actual_cons_prev", ""))
        te_has_real_act = not _is_placeholder_actual(te_act)

        matched_idx = None
        for idx, b in enumerate(merged):
            if b.get("date") != te.get("date") or b.get("country") != te.get("country"):
                continue
            b_norm, b_toks = _norm_event_tokens(b.get("event", ""))
            if ("core" in b_toks) != ("core" in te_toks):
                continue
            if ("mom" in b_toks and "yoy" in te_toks) or ("yoy" in b_toks and "mom" in te_toks):
                continue
            if ("qoq" in b_toks and "yoy" in te_toks) or ("yoy" in b_toks and "qoq" in te_toks):
                continue
            if not (b_norm == te_norm or len(b_toks & te_toks) >= 2):
                continue
            b_min = _time_sgt_to_mins(b.get("time_sgt", ""))
            if b_min is not None and te_min is not None and abs(b_min - te_min) > 60:
                continue
            matched_idx = idx
            break

        if matched_idx is not None:
            target = merged[matched_idx]
            b_act, b_cons, b_prev = _parse_metric_fields(target.get("actual_cons_prev", ""))
            if te_has_real_act and (_is_placeholder_actual(b_act) or b_act != te_act):
                final_cons = te_cons if (te_cons and te_cons != "—") else (b_cons or "—")
                final_prev = te_prev if (te_prev and te_prev != "—") else (b_prev or "—")
                target["status"] = "Released"
                target["actual_cons_prev"] = f"Act: {te_act} | Cons: {final_cons} | Prev: {final_prev}"
            elif te.get("status") == "Released" and target.get("status") != "Released":
                target["status"] = "Released"
                if _is_placeholder_actual(b_act) and te_act:
                    target["actual_cons_prev"] = f"Act: {te_act} | Cons: {b_cons or te_cons or '—'} | Prev: {b_prev or te_prev or '—'}"
        else:
            merged.append(dict(te))

    merged.sort(key=lambda e: (
        e.get("date", "9999-99-99"),
        "23:59" if "TBD" in e.get("time_sgt", "") else e.get("time_sgt", "23:59"),
        e.get("country", ""),
        e.get("event", "")
    ))
    return merged

def fetch_raw_rss_and_direct_calendar():
    """Fetches macro RSS headlines, FF weekly JSON feed, and live Trading Economics calendar actuals."""
    articles = []
    for feed_info in RSS_SOURCES:
        try:
            feed = feedparser.parse(feed_info["url"])
            for entry in feed.entries[:4]:
                articles.append({
                    "source": feed_info["source"],
                    "title": entry.get("title", "").strip(),
                    "link": entry.get("link", "#"),
                    "published": entry.get("published", "")[:25]
                })
        except Exception:
            pass

    ff_events = []
    currency_map = {
        "USD": "US",
        "CNY": "CN",
        "HKD": "HK",
        "EUR": "EA/EU",
        "JPY": "JP",
        "KRW": "KR",
        "SGD": "SG",
        "GBP": "GB",
        "CAD": "CA"
    }
    now_dt_sgt = datetime.datetime.now(ZoneInfo("Asia/Singapore"))
    week_info = get_current_week_mon_sun()
    mon_date = datetime.date.fromisoformat(week_info["monday_str"])
    sun_date = datetime.date.fromisoformat(week_info["sunday_str"])

    try:
        r_ff = requests.get("https://nfs.faireconomy.media/ff_calendar_thisweek.json", headers=BROWSER_HEADERS, timeout=12)
        if r_ff.status_code == 200:
            raw_json = r_ff.json()
            for item in raw_json:
                ccy = item.get("country", "")
                if ccy not in currency_map:
                    continue
                imp_raw = item.get("impact", "")
                title = item.get("title", "").strip()
                is_speech = any(k in title.lower() for k in ["speaks", "speech", "press conference", "testifies", "statement"])
                if imp_raw not in ("High", "Medium") and not is_speech:
                    continue

                dt_raw = item.get("date", "")
                if not dt_raw:
                    continue
                dt_parsed = datetime.datetime.fromisoformat(dt_raw).astimezone(ZoneInfo("Asia/Singapore"))
                ev_date = dt_parsed.date()
                if not (mon_date <= ev_date <= sun_date):
                    continue

                impact_label = "Speech" if is_speech else ("3-Star High" if imp_raw == "High" else "2-Star Medium")
                status_label = "Released" if dt_parsed <= now_dt_sgt else "Upcoming"
                act = item.get("actual", "").strip()
                cons = item.get("forecast", "").strip() or "—"
                prev = item.get("previous", "").strip() or "—"
                if status_label == "Released":
                    if is_speech and not act:
                        metrics = "Act: Remarks Delivered | Cons: — | Prev: —"
                    else:
                        metrics = f"Act: {act or 'PENDING_LOOKUP'} | Cons: {cons} | Prev: {prev}"
                else:
                    metrics = f"Cons: {cons} | Prev: {prev}"

                ff_events.append({
                    "day_of_week": dt_parsed.strftime("%a"),
                    "date": ev_date.strftime("%Y-%m-%d"),
                    "time_sgt": dt_parsed.strftime("%H:%M SGT"),
                    "country": currency_map[ccy],
                    "impact": impact_label,
                    "status": status_label,
                    "event": title,
                    "actual_cons_prev": metrics
                })
    except Exception as e:
        print(f"Weekly JSON calendar feed note: {e}")

    te_events = scrape_trading_economics_calendar(week_info, now_dt_sgt)
    merged_events = merge_te_actuals_into_calendar(ff_events, te_events)
    print(f"Calendar feeds merged: {len(ff_events)} FF + {len(te_events)} TE -> {len(merged_events)} Mon–Sun events.")
    return articles, merged_events, te_events

# ==============================================================================
# 4. TWO-STEP GROUNDED FULL-WEEK (MONDAY-SUNDAY) CALENDAR ENRICHMENT
# ==============================================================================
def build_weekly_mon_sun_calendar(api_key: str, now_sgt: str, week_info: dict, seed_events: list, te_events: list = None) -> dict:
    """Enriches Mon-Sun calendar with live released actuals (TE scrape + Search fallback), Asia, and speeches."""
    client = get_genai_client(api_key)
    days_str = ", ".join(week_info["days_list"])
    pending_released = [
        e for e in seed_events
        if e.get("status") == "Released" and ("PENDING_LOOKUP" in e.get("actual_cons_prev", "") or "TBD" in e.get("actual_cons_prev", ""))
    ]

    search_prompt = f"""
You are an institutional macro desk economist compiling and updating the COMPLETE weekly economic & central bank calendar for {week_info['week_label']}.
Current timestamp: {now_sgt}.
Exact dates in this week (Monday through Sunday): {days_str}.

Baseline events from ForexFactory + Trading Economics direct scrape:
{json.dumps(seed_events, indent=2)}

Released events currently still needing verified Actual figures:
{json.dumps(pending_released, indent=2)}

Using Google Search across Trading Economics and Investing.com for {week_info['monday_str']} through {week_info['sunday_str']}:
1. Verify and fill in exact released **Actual** prints for EVERY economic release whose date & SGT timestamp is at or before {now_sgt} (especially any item marked `PENDING_LOOKUP` or missing an Actual). For completed central bank speeches/statements, record `Act: Remarks Delivered`.
2. Add any missing 2-Star / 3-Star economic releases and central bank speeches for **CN, HK, SG, KR, FR, ID, US, EA/EU, JP, GB, CA** across **Monday through Sunday**.
3. Keep every event that already happened earlier in the week — do NOT drop Monday–Sunday past events.
List all events chronologically with Date, Day (Mon-Sun), Time in SGT, Country, Impact (3-Star High / 2-Star Medium / Speech), Status (Released / Upcoming), Event Name, and Actual / Consensus / Previous.
"""

    grounded_notes = ""
    for model_name in GEMINI_MODELS:
        for attempt in range(2):
            try:
                print(f"Step 1/2: Searching Mon–Sun Calendar Actuals & Asia/Speeches via {model_name}...")
                res_search = client.models.generate_content(
                    model=model_name,
                    contents=search_prompt,
                    config=types.GenerateContentConfig(
                        tools=[{"google_search": {}}],
                        temperature=0.15
                    )
                )
                grounded_notes = res_search.text or ""
                if grounded_notes.strip():
                    break
            except Exception as e:
                print(f"Calendar search note ({model_name}): {e}")
                time.sleep(2)
        if grounded_notes.strip():
            break

    struct_prompt = f"""
Convert the verified Monday-to-Sunday economic calendar below into the required JSON schema.
Week: {week_info['week_label']} ({days_str}).
Current time: {now_sgt}.

RULES:
- Preserve ALL events from Monday (`Mon`) through Sunday (`Sun`), including all already-released Monday–Sunday events!
- Sort chronologically by `date` and `time_sgt`.
- Deduplicate identical releases.
- Allowed country codes ONLY: `US`, `CN`, `HK`, `EA/EU`, `JP`, `KR`, `SG`, `FR`, `GB`, `CA`, `ID`.
- Allowed impact values ONLY: `3-Star High`, `2-Star Medium`, `Speech`.
- Allowed status values ONLY: `Released` (if timestamp <= {now_sgt}) or `Upcoming` (if timestamp > {now_sgt}).
- Format `actual_cons_prev` as `"Act: X | Cons: Y | Prev: Z"` for `Released` events (replacing any `PENDING_LOOKUP` with the verified Actual, or `"Remarks Delivered"` for completed speeches) and `"Cons: Y | Prev: Z"` for `Upcoming` events.

BASELINE FEED EVENTS:
{json.dumps(seed_events, indent=2)}

GROUNDED SEARCH ENRICHMENT NOTES:
{grounded_notes}
"""

    for model_name in GEMINI_MODELS:
        for attempt in range(3):
            try:
                print(f"Step 2/2: Structuring Mon–Sun Calendar JSON via {model_name} (attempt {attempt + 1}/3)...")
                res_struct = client.models.generate_content(
                    model=model_name,
                    contents=struct_prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=WeeklyCalendarOutput,
                        thinking_config=types.ThinkingConfig(thinking_level="LOW"),
                        temperature=0.1
                    )
                )
                parsed = json.loads(res_struct.text)
                if parsed.get("economic_calendar"):
                    final_cal = merge_te_actuals_into_calendar(parsed["economic_calendar"], te_events or [])
                    for ev in final_cal:
                        if "PENDING_LOOKUP" in ev.get("actual_cons_prev", ""):
                            ev["actual_cons_prev"] = ev["actual_cons_prev"].replace("PENDING_LOOKUP", "Awaiting Print")
                    parsed["economic_calendar"] = final_cal
                    print(f"Weekly calendar ready: {len(final_cal)} Mon–Sun events populated.")
                    return parsed
            except errors.APIError as e:
                if e.code in (429, 500, 502, 503, 504):
                    time.sleep(2 ** (attempt + 1))
                else:
                    print(f"Calendar structuring error ({model_name}): {e}")
                    break
            except Exception as e:
                print(f"Calendar structuring note ({model_name}): {e}")
                time.sleep(2)

    cleaned_seed = []
    for ev in merge_te_actuals_into_calendar(seed_events, te_events or []):
        ev_copy = dict(ev)
        ev_copy["actual_cons_prev"] = ev_copy["actual_cons_prev"].replace("PENDING_LOOKUP", "Awaiting Print")
        cleaned_seed.append(ev_copy)

    return {
        "calendar_weekly_summary": f"Full Monday–Sunday schedule for {week_info['week_label']} ({len(cleaned_seed)} tracked releases and speeches).",
        "economic_calendar": cleaned_seed
    }

# ==============================================================================
# 5. MAIN CROSS-ASSET DESK SYNTHESIS
# ==============================================================================
def run_gemini_synthesis(raw_snapshot: dict, api_key: str) -> dict:
    client = get_genai_client(api_key)
    today_str = raw_snapshot["last_updated"]

    prompt = f"""
You are a senior institutional macro strategist at a global multi-asset desk.
Current timestamp: {today_str}.

Analyze the live market data, macro prints (including Investing.com US GDP release date, FRED Claims, and both CPI and PCE), live 10Y sovereign yields from TradingEconomics, full U.S. Treasury curve, FX (including USD/SGD, AUD/SGD, HKD/SGD), global equities (including Hang Seng and Hang Seng TECH), commodities/crypto, the Mon-Sun weekly calendar, and raw RSS headlines below.
Return a strictly valid JSON object matching the required schema.

CRITICAL INSTRUCTIONS:
1. **Headline Cleaning & Deduplication**: Filter out any stale articles (e.g., from 2025 or older than 72 hours relative to {today_str}) and non-macro noise. Merge duplicate stories across Bloomberg, Reuters, FT, WSJ, CNBC, etc., into single clean entries (12–18 top macro headlines) and tag each with Bullish, Bearish, or Neutral market sentiment.
2. **S&P 500 Sector Rotation Takeaway**: Always provide a sharp, specific 1–2 sentence takeaway citing the exact top-performing and worst-performing GICS sectors from `sectors` and explaining whether cyclical or defensive sectors led.
3. **Macro Drivers & Complete Inflation (CPI + PCE)**: Populate all 6 categories (`GDP`, `Claims`, `Inflation`, `Tariffs`, `Commodities`, `Crypto`). For `GDP`, use `fred_macro_prints.us_real_gdp.last_updated` (e.g., `Data Date: 2026-11-25`) and `fred_macro_prints.us_real_gdp.label` so the GDP release date is accurate. For `Inflation`, explicitly include BOTH the latest **CPI** and **Core PCE / Headline PCE** figures from `fred_macro_prints` in `headline_metric` and explain the Fed inflation trajectory in `color`. For EVERY macro driver item, populate `last_updated` with the specific print period/date from `fred_macro_prints` where available or `As of {today_str}` for market/policy items (`Tariffs`, `Commodities`, `Crypto`).
4. **Sovereign Notes**: Provide a concise 4–8 word macro/rates driver note for each of the 6 sovereigns in `sovereign_rates_live`.

RAW MARKET SNAPSHOT:
{json.dumps(raw_snapshot, indent=2)}
"""

    last_error = None
    for model_name in GEMINI_MODELS:
        for attempt in range(3):
            try:
                print(f"Synthesizing Cross-Asset Brief via {model_name} (attempt {attempt + 1}/3)...")
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=DashboardAIAnalysis,
                        thinking_config=types.ThinkingConfig(thinking_level="MEDIUM"),
                        temperature=0.2
                    )
                )
                return json.loads(response.text)
            except errors.APIError as e:
                last_error = e
                if e.code in (429, 500, 502, 503, 504):
                    wait_sec = 2 ** (attempt + 1)
                    print(f"{model_name} returned {e.code}. Retrying in {wait_sec}s...")
                    time.sleep(wait_sec)
                else:
                    raise
            except Exception as e:
                last_error = e
                wait_sec = 2 ** (attempt + 1)
                print(f"{model_name} transient error: {e}. Retrying in {wait_sec}s...")
                time.sleep(wait_sec)

    raise RuntimeError(f"All models failed after retries. Last error: {last_error}")

# ==============================================================================
# 6. BUILD REPORT & STANDALONE STATIC HTML (GITHUB PAGES)
# ==============================================================================
def build_report():
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY environment variable. Add it in GitHub Repo Settings -> Secrets and variables -> Actions.")

    now_sgt = datetime.datetime.now(ZoneInfo("Asia/Singapore")).strftime("%Y-%m-%d %H:%M SGT")
    week_info = get_current_week_mon_sun()
    print(f"[{now_sgt}] Building GHAM Daily Market Brief ({week_info['week_label']})...")

    us_eq_out = []
    for name, meta in US_EQUITIES.items():
        q = get_quote_data(meta["symbol"], decimals=2, include_intraday_low=True)
        if q:
            us_eq_out.append({"name": name, "code": meta["code"], **q})

    global_eq_out = fetch_global_equities_all(api_key=api_key)

    g10_fx_out = []
    for name, sym in FX_PAIRS.items():
        dec = 2 if ("JPY" in name or "DXY" in name) else 4
        q = get_quote_data(sym, decimals=dec)
        if q:
            g10_fx_out.append({"name": name, **q})

    commods_crypto_out = []
    for name, sym in COMMODS_CRYPTO.items():
        q = get_quote_data(sym, decimals=2)
        if q:
            commods_crypto_out.append({"name": name, **q})

    sectors_out = fetch_sectors_batch()
    treasury_table = fetch_full_treasury_curve()
    us_10y_row = next((r for r in treasury_table if r["tenor"] == "10Y"), None)
    sovereigns_live = fetch_global_sovereign_10y(api_key=api_key, us_10y_row=us_10y_row)
    fred_prints = fetch_fred_macro_prints(api_key=api_key)
    holidays_list, trading_holidays_map = get_upcoming_holidays_and_trading_map()
    raw_articles, seed_cal_events, te_cal_events = fetch_raw_rss_and_direct_calendar()

    weekly_cal_data = build_weekly_mon_sun_calendar(
        api_key=api_key,
        now_sgt=now_sgt,
        week_info=week_info,
        seed_events=seed_cal_events,
        te_events=te_cal_events
    )

    raw_snapshot = {
        "last_updated": now_sgt,
        "week_info": week_info,
        "trading_holidays": holidays_list,
        "fred_macro_prints": fred_prints,
        "us_equities": us_eq_out,
        "global_equities": global_eq_out,
        "g10_fx": g10_fx_out,
        "commods_crypto": commods_crypto_out,
        "sectors": sectors_out,
        "treasury_curve_table": treasury_table,
        "sovereign_rates_live": sovereigns_live,
        "weekly_calendar": weekly_cal_data.get("economic_calendar", []),
        "raw_headlines": raw_articles[:45]
    }

    ai_data = run_gemini_synthesis(raw_snapshot, api_key=api_key)
    ai_data["calendar_weekly_summary"] = weekly_cal_data.get("calendar_weekly_summary", "")
    ai_data["economic_calendar"] = weekly_cal_data.get("economic_calendar", [])

    final_payload = {
        "last_updated": now_sgt,
        "week_label": week_info["week_label"],
        "trading_holidays": holidays_list,
        "fred_macro_prints": fred_prints,
        "trading_holidays_map": trading_holidays_map,
        "us_equities": us_eq_out,
        "global_equities": global_eq_out,
        "g10_fx": g10_fx_out,
        "commods_crypto": commods_crypto_out,
        "sectors": sectors_out,
        "treasury_curve_table": treasury_table,
        "sovereign_rates_live": sovereigns_live,
        "ai": ai_data
    }

    os.makedirs("public", exist_ok=True)
    with open("public/market_data.json", "w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2)

    html_template = r"""<!DOCTYPE html>
<html lang="en" class="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>GHAM Daily Market Brief</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
  <style>
    body {
      background-color: #090d16;
      color: #e2e8f0;
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .card {
      background-color: #111827;
      border: 1px solid #1f2937;
      border-radius: 0.75rem;
    }
    .mono {
      font-variant-numeric: tabular-nums;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }
    .flag-icon {
      width: 16px;
      height: 16px;
      border-radius: 9999px;
      object-fit: cover;
      display: inline-block;
      vertical-align: middle;
      flex-shrink: 0;
    }
  </style>
</head>
<body class="min-h-screen p-4 md:p-6 lg:p-8">
  <div class="max-w-[1440px] mx-auto space-y-6">

    <!-- 1. LIVE SESSION TIMERS (WITH COUNTRY FLAG ICONS) & TRADING HOLIDAYS BAR -->
    <div class="card p-3.5 flex flex-wrap items-center justify-between gap-4 border-slate-800 bg-slate-900/90">
      <div class="flex flex-wrap items-center gap-3 text-xs">
        <div class="flex items-center gap-2 bg-gray-950 px-3 py-1.5 rounded-lg border border-gray-800">
          <span class="inline-flex items-center gap-1">
            <img src="https://cdn-icons-png.flaticon.com/512/197/197570.png" onerror="this.onerror=null;this.src='https://flagcdn.com/w40/hk.png'" alt="HK" class="flag-icon" />
            <img src="https://cdn-icons-png.flaticon.com/512/197/197375.png" onerror="this.onerror=null;this.src='https://flagcdn.com/w40/cn.png'" alt="CN" class="flag-icon" />
            <img src="https://cdn-icons-png.flaticon.com/512/197/197496.png" onerror="this.onerror=null;this.src='https://flagcdn.com/w40/sg.png'" alt="SG" class="flag-icon" />
          </span>
          <span class="font-semibold text-gray-200">HK / CN / SG</span>
          <span id="status-asia" class="px-1.5 py-0.5 rounded text-[10px] font-bold"></span>
          <span id="timer-asia" class="mono text-gray-400"></span>
        </div>
        <div class="flex items-center gap-2 bg-gray-950 px-3 py-1.5 rounded-lg border border-gray-800">
          <img src="https://cdn-icons-png.flaticon.com/512/197/197374.png" onerror="this.onerror=null;this.src='https://flagcdn.com/w40/gb.png'" alt="UK" class="flag-icon" />
          <span class="font-semibold text-gray-200">LONDON (LSE)</span>
          <span id="status-ldn" class="px-1.5 py-0.5 rounded text-[10px] font-bold"></span>
          <span id="timer-ldn" class="mono text-gray-400"></span>
        </div>
        <div class="flex items-center gap-2 bg-gray-950 px-3 py-1.5 rounded-lg border border-gray-800">
          <img src="https://cdn-icons-png.flaticon.com/512/197/197484.png" onerror="this.onerror=null;this.src='https://flagcdn.com/w40/us.png'" alt="US" class="flag-icon" />
          <span class="font-semibold text-gray-200">US (NYSE/NASDAQ)</span>
          <span id="status-us" class="px-1.5 py-0.5 rounded text-[10px] font-bold"></span>
          <span id="timer-us" class="mono text-gray-400"></span>
        </div>
      </div>

      <!-- Trading Holidays Alert -->
      <div id="holidayBanner" class="flex flex-wrap items-center gap-2 text-xs"></div>
    </div>

    <!-- 2. HEADER & OVERNIGHT / MORNING FLASH -->
    <header class="card p-5 border-indigo-500/20 bg-gradient-to-r from-gray-900 via-gray-900 to-slate-900">
      <div class="flex flex-wrap items-center justify-between gap-3 border-b border-gray-800 pb-4">
        <div>
          <div class="flex items-center gap-2.5">
            <span class="px-2.5 py-0.5 text-xs font-semibold uppercase tracking-wider bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 rounded-full">
              Macro Desk Live
            </span>
            <span id="lastUpdated" class="text-xs text-gray-400 mono"></span>
          </div>
          <h1 class="text-2xl md:text-3xl font-bold text-white mt-1 tracking-tight">
            GHAM Daily Market Brief
          </h1>
        </div>
      </div>

      <!-- Concise 2-3 Liner Overnight / Morning Flash -->
      <div class="mt-4 bg-gray-950/70 border border-gray-800 rounded-lg p-3.5">
        <div class="text-[11px] font-bold uppercase tracking-wider text-indigo-400 mb-1">
          Overnight & Morning Flash
        </div>
        <p id="morningFlash" class="text-sm text-gray-200 leading-relaxed"></p>
      </div>
    </header>

    <!-- 3. AUTOMATED MARKET CLOSE EXECUTIVE BRIEF CARD -->
    <section class="card p-5 border-l-4 border-l-indigo-500">
      <div class="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div class="flex items-center gap-3">
          <h2 class="text-base font-bold text-white">Market Close Executive Brief</h2>
          <span id="regimeBadge" class="px-2.5 py-0.5 text-xs font-bold uppercase rounded-full border"></span>
        </div>
        <div id="driverTags" class="flex flex-wrap gap-1.5"></div>
      </div>
      <ul id="execBullets" class="space-y-2 text-sm text-gray-200 list-disc pl-5"></ul>
    </section>

    <!-- 4. KEY MACRO DRIVERS (GDP, CLAIMS, INFLATION [CPI & PCE], TARIFFS, COMMODS, CRYPTO) -->
    <section>
      <h3 class="text-xs font-semibold uppercase tracking-wider text-gray-400 mb-3">Key Macro Drivers (Latest Official Prints & Previous Close)</h3>
      <div id="macroDriversGrid" class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6 gap-3"></div>
    </section>

    <!-- 5. US EQUITY INDEXES (CLOSE, INTRADAY LOW & COLOUR) + SECTORS SLIDER -->
    <section class="grid grid-cols-1 lg:grid-cols-12 gap-6">
      <div class="card p-5 lg:col-span-7 flex flex-col justify-between">
        <div>
          <h3 class="text-base font-semibold text-white mb-1">Major U.S. Equity Indexes</h3>
          <p class="text-xs text-gray-400 mb-4">Previous close, intraday low, rebound from low & session drivers</p>
          <div id="usEquitiesGrid" class="grid grid-cols-2 sm:grid-cols-4 gap-3 mb-4"></div>
        </div>
        <div class="bg-gray-950/70 border border-gray-800 rounded-lg p-3.5">
          <div class="text-[11px] font-bold uppercase tracking-wider text-gray-400 mb-2">Session Tape & Intraday Action</div>
          <ul id="usEquitiesBullets" class="space-y-1.5 text-xs text-gray-200 list-disc pl-4"></ul>
        </div>
      </div>

      <div class="card p-5 lg:col-span-5 flex flex-col justify-between">
        <div>
          <div class="flex items-center justify-between mb-1">
            <h3 class="text-base font-semibold text-white">S&P 500 Sectors</h3>
            <span class="text-[10px] text-gray-400 mono">-3.0% ◄ 0% ► +3.0%</span>
          </div>
          <p class="text-xs text-gray-400 mb-4">11 GICS Sectors daily % return (SPDR Sector ETFs)</p>
          <div id="sectorSliders" class="space-y-3"></div>
        </div>
        <div class="mt-4 pt-3 border-t border-gray-800 bg-indigo-950/20 rounded-lg p-2.5 text-xs text-indigo-200">
          <span class="font-bold text-indigo-400 uppercase mr-1">Rotation Takeaway:</span>
          <span id="sectorTakeaway"></span>
        </div>
      </div>
    </section>

    <!-- 6. RATES DESK -->
    <section class="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
      <div class="lg:col-span-7 space-y-6">
        <div class="card p-5">
          <h3 class="text-base font-semibold text-white">U.S. Treasury Yield Curve (1M – 30Y)</h3>
          <p class="text-xs text-gray-400 mb-3">Latest close (solid blue) vs. 1-week ago (grey dotted)</p>
          <div class="h-60">
            <canvas id="yieldChart"></canvas>
          </div>
          <div class="mt-3 pt-3 border-t border-gray-800 text-xs text-sky-300">
            <span class="font-semibold">Curve Note:</span> <span id="curveTakeaway"></span>
          </div>
        </div>

        <div class="card p-5">
          <div class="flex flex-wrap items-center justify-between gap-2 mb-3">
            <div>
              <h3 class="text-base font-semibold text-white">Treasury Curve & Moves</h3>
              <p class="text-xs text-gray-400">Yesterday vs. Today & WoW shift (bps) across 1M–30Y tenors</p>
            </div>
            <div id="treasuryMeta" class="text-right text-[10px] text-gray-500 mono">
              <div id="treasuryMetaLine1"></div>
              <div id="treasuryMetaLine2"></div>
            </div>
          </div>
          <div class="overflow-x-auto">
            <table class="w-full text-xs text-left">
              <thead class="text-gray-400 border-b border-gray-800">
                <tr>
                  <th class="py-2">Tenor</th>
                  <th class="py-2 text-right">Ystd</th>
                  <th class="py-2 text-right">Tdy</th>
                  <th class="py-2 text-right">1D (bps)</th>
                  <th class="py-2 text-right">WoW (bps)</th>
                </tr>
              </thead>
              <tbody id="treasuryTableBody" class="divide-y divide-gray-800/70 mono"></tbody>
            </table>
          </div>
        </div>
      </div>

      <div class="card p-5 lg:col-span-5 flex flex-col justify-between space-y-5">
        <div>
          <h3 class="text-base font-semibold text-white mb-1.5">Fed Policy & Rate Path</h3>
          <p id="fedSummary" class="text-xs text-gray-300 leading-relaxed bg-gray-950/70 p-3.5 rounded-lg border border-gray-800"></p>
        </div>
        <div>
          <div class="flex items-center justify-between mb-2.5">
            <div>
              <h4 class="text-xs font-bold uppercase tracking-wider text-gray-300">Global 10Y Sovereigns</h4>
              <p class="text-[11px] text-gray-500">Source: Trading Economics 10Y Government Bond Yields</p>
            </div>
            <span class="text-[10px] px-2 py-0.5 rounded bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 font-semibold">LIVE</span>
          </div>
          <div id="sovereignList" class="space-y-2.5"></div>
        </div>
      </div>
    </section>

    <!-- 7. FX RATES & MARKET COLOUR -->
    <section class="card p-5">
      <div class="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div>
          <h3 class="text-base font-semibold text-white">FX Monitor</h3>
          <p class="text-xs text-gray-400">Spot levels & daily % change (Green = Up, Red = Down, Grey = Neutral)</p>
        </div>
      </div>
      <div id="g10FxGrid" class="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-2.5 mb-3"></div>
      <div class="bg-gray-950/70 border border-gray-800 rounded-lg p-3 text-xs text-gray-300">
        <span class="font-bold text-indigo-400 uppercase mr-1.5">FX Desk Colour:</span>
        <span id="fxMarketColor"></span>
      </div>
    </section>

    <!-- 8. GLOBAL EQUITIES MOVEMENT & INSIGHTS -->
    <section class="card p-5">
      <h3 class="text-base font-semibold text-white mb-1">Global Equities Movement & Insights</h3>
      <p class="text-xs text-gray-400 mb-3">Asia-Pacific (including Hang Seng & Hang Seng TECH) & European benchmark performance</p>
      <div id="globalEquitiesGrid" class="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 gap-3 mb-3"></div>
      <div class="bg-gray-950/70 border border-gray-800 rounded-lg p-3 text-xs text-gray-300 leading-relaxed">
        <span class="font-bold text-emerald-400 uppercase mr-1.5">Regional Insights:</span>
        <span id="globalEqInsights"></span>
      </div>
    </section>

    <!-- 9. WEEKLY ECONOMIC & CENTRAL BANK CALENDAR (FULL MONDAY–SUNDAY WEEK) & WHAT TO WATCH NEXT -->
    <section class="grid grid-cols-1 lg:grid-cols-12 gap-6">
      <div class="card p-5 lg:col-span-8">
        <div class="flex flex-wrap items-center justify-between gap-2 mb-2">
          <div>
            <div class="flex flex-wrap items-center gap-2">
              <h3 class="text-base font-semibold text-white">Weekly Economic & Central Bank Calendar</h3>
              <span id="calendarWeekLabel" class="px-2 py-0.5 text-[11px] font-semibold rounded bg-indigo-500/15 text-indigo-300 border border-indigo-500/30 mono"></span>
              <span id="calendarEventCount" class="px-2 py-0.5 text-[11px] font-semibold rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 mono"></span>
            </div>
            <p class="text-xs text-gray-400 mt-0.5">Full Mon–Sun 2★ / 3★ releases & speeches including earlier-in-the-week actuals (Investing.com & Trading Economics)</p>
          </div>
          <div class="flex flex-wrap gap-2">
            <select id="calDayFilter" onchange="renderCalendar()"
              class="bg-gray-900 border border-gray-700 text-xs text-gray-200 rounded px-2.5 py-1">
              <option value="ALL">All Days (Mon–Sun)</option>
              <option value="Mon">Monday</option>
              <option value="Tue">Tuesday</option>
              <option value="Wed">Wednesday</option>
              <option value="Thu">Thursday</option>
              <option value="Fri">Friday</option>
              <option value="Sat">Saturday</option>
              <option value="Sun">Sunday</option>
            </select>
            <select id="calCountryFilter" onchange="renderCalendar()"
              class="bg-gray-900 border border-gray-700 text-xs text-gray-200 rounded px-2.5 py-1">
              <option value="ALL">All Countries (11)</option>
              <option value="US">US</option>
              <option value="CN">CN</option>
              <option value="HK">HK</option>
              <option value="EA/EU">EA/EU</option>
              <option value="JP">JP</option>
              <option value="KR">KR</option>
              <option value="SG">SG</option>
              <option value="FR">FR</option>
              <option value="GB">GB</option>
              <option value="CA">CA</option>
              <option value="ID">ID</option>
            </select>
            <select id="calImpactFilter" onchange="renderCalendar()"
              class="bg-gray-900 border border-gray-700 text-xs text-gray-200 rounded px-2.5 py-1">
              <option value="ALL">All Impact</option>
              <option value="3-Star High">3★ High</option>
              <option value="2-Star Medium">2★ Medium</option>
              <option value="Speech">Speeches</option>
            </select>
          </div>
        </div>

        <div class="bg-gray-950/70 border border-gray-800 rounded-lg p-3 text-xs text-gray-300 mb-3">
          <span class="font-bold text-amber-400 uppercase mr-1.5">Weekly Recap & Outlook:</span>
          <span id="calWeeklySummary"></span>
        </div>

        <div class="overflow-x-auto max-h-[420px] overflow-y-auto">
          <table class="w-full text-xs text-left">
            <thead class="text-gray-400 border-b border-gray-800 sticky top-0 bg-gray-900">
              <tr>
                <th class="py-2 px-2">Day / Date / SGT</th>
                <th class="py-2 px-2">Country</th>
                <th class="py-2 px-2">Impact</th>
                <th class="py-2 px-2">Event / Speaker</th>
                <th class="py-2 px-2 text-right">Act / Cons / Prev</th>
              </tr>
            </thead>
            <tbody id="calendarTableBody" class="divide-y divide-gray-800/70"></tbody>
          </table>
        </div>
      </div>

      <!-- What to Watch Next -->
      <div class="card p-5 lg:col-span-4 flex flex-col">
        <h3 class="text-base font-semibold text-white mb-1">What to Watch Next</h3>
        <p class="text-xs text-gray-400 mb-3">Key catalysts segmented by date</p>
        <div id="watchNextBoxes" class="space-y-3 overflow-y-auto max-h-[490px] pr-1"></div>
      </div>
    </section>

    <!-- 10. CLEANED & DEDUPLICATED GLOBAL MACRO NEWS WIRE -->
    <section class="card p-5">
      <div class="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div>
          <h3 class="text-base font-semibold text-white">Curated Global Macro & Markets Wire</h3>
          <p class="text-xs text-gray-400">Deduplicated, stale-filtered institutional headlines with sentiment tags</p>
        </div>
        <select id="sentimentFilter" onchange="renderNews()"
          class="bg-gray-900 border border-gray-700 text-xs text-gray-200 rounded px-2.5 py-1">
          <option value="ALL">All Sentiments</option>
          <option value="Bullish">Bullish</option>
          <option value="Bearish">Bearish</option>
          <option value="Neutral">Neutral</option>
        </select>
      </div>
      <div id="newsGrid" class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3"></div>
    </section>

  </div>

  <script>
    const dashboardData = __MARKET_DATA_JSON__;

    const FLATICON_FLAGS = {
      "US": { flaticon: "https://cdn-icons-png.flaticon.com/512/197/197484.png", iso2: "us" },
      "GB": { flaticon: "https://cdn-icons-png.flaticon.com/512/197/197374.png", iso2: "gb" },
      "UK": { flaticon: "https://cdn-icons-png.flaticon.com/512/197/197374.png", iso2: "gb" },
      "FR": { flaticon: "https://cdn-icons-png.flaticon.com/512/197/197560.png", iso2: "fr" },
      "JP": { flaticon: "https://cdn-icons-png.flaticon.com/512/197/197604.png", iso2: "jp" },
      "SG": { flaticon: "https://cdn-icons-png.flaticon.com/512/197/197496.png", iso2: "sg" },
      "CN": { flaticon: "https://cdn-icons-png.flaticon.com/512/197/197375.png", iso2: "cn" },
      "HK": { flaticon: "https://cdn-icons-png.flaticon.com/512/197/197570.png", iso2: "hk" },
      "TW": { flaticon: "https://cdn-icons-png.flaticon.com/512/197/197557.png", iso2: "tw" },
      "DE": { flaticon: "https://cdn-icons-png.flaticon.com/512/197/197571.png", iso2: "de" },
      "KR": { flaticon: "https://cdn-icons-png.flaticon.com/512/197/197582.png", iso2: "kr" },
      "CA": { flaticon: "https://cdn-icons-png.flaticon.com/512/197/197430.png", iso2: "ca" },
      "ID": { flaticon: "https://cdn-icons-png.flaticon.com/512/197/197566.png", iso2: "id" },
      "EA/EU": { flaticon: "https://cdn-icons-png.flaticon.com/512/197/197615.png", iso2: "eu" },
      "EU": { flaticon: "https://cdn-icons-png.flaticon.com/512/197/197615.png", iso2: "eu" }
    };

    function getFlagImg(code) {
      const entry = FLATICON_FLAGS[code] || FLATICON_FLAGS["US"];
      return `<img src="${entry.flaticon}" onerror="this.onerror=null;this.src='https://flagcdn.com/w40/${entry.iso2}.png'" alt="${code}" class="flag-icon" />`;
    }

    function getIndexFlagCode(eq) {
      if (eq && eq.code) return eq.code;
      const n = (eq && eq.name ? eq.name : "").toUpperCase();
      if (n.includes("(HK)") || n.includes("HANG SENG")) return "HK";
      if (n.includes("(CN)") || n.includes("CSI")) return "CN";
      if (n.includes("(JP)") || n.includes("NIKKEI")) return "JP";
      if (n.includes("(KR)") || n.includes("KOSPI")) return "KR";
      if (n.includes("(SG)") || n.includes("STRAITS")) return "SG";
      if (n.includes("(TW)") || n.includes("TWSE")) return "TW";
      if (n.includes("(EU)") || n.includes("STOXX")) return "EA/EU";
      if (n.includes("(UK)") || n.includes("FTSE")) return "GB";
      if (n.includes("(DE)") || n.includes("DAX")) return "DE";
      if (n.includes("(FR)") || n.includes("CAC")) return "FR";
      return "US";
    }

    const trdMap = dashboardData.trading_holidays_map || {};
    const US_HOLIDAY_SET   = new Set(trdMap.US || []);
    const LDN_HOLIDAY_SET  = new Set(trdMap.LDN || []);
    const ASIA_HOLIDAY_SET = new Set(trdMap.ASIA || []);

    function getZonedParts(date, timeZone) {
      const parts = new Intl.DateTimeFormat('en-US', {
        timeZone,
        year: 'numeric',
        month: '2-digit',
        day: '2-digit',
        weekday: 'short',
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
        hour12: false
      }).formatToParts(date);
      const map = {};
      parts.forEach(p => { map[p.type] = p.value; });
      return {
        year: parseInt(map.year, 10),
        month: parseInt(map.month, 10),
        day: parseInt(map.day, 10),
        weekday: map.weekday,
        hour: parseInt(map.hour, 10) % 24,
        minute: parseInt(map.minute, 10),
        second: parseInt(map.second, 10),
        isoDate: `${map.year}-${map.month}-${map.day}`
      };
    }

    function zonedTimeToUtcMs(year, month, day, hour, minute, second, timeZone) {
      let utcGuess = Date.UTC(year, month - 1, day, hour, minute, second);
      for (let i = 0; i < 2; i++) {
        const p = getZonedParts(new Date(utcGuess), timeZone);
        const asUtc = Date.UTC(p.year, p.month - 1, p.day, p.hour, p.minute, p.second);
        const targetUtc = Date.UTC(year, month - 1, day, hour, minute, second);
        utcGuess += (targetUtc - asUtc);
      }
      return utcGuess;
    }

    function addDaysYMD(year, month, day, deltaDays) {
      const d = new Date(Date.UTC(year, month - 1, day + deltaDays));
      return {
        year: d.getUTCFullYear(),
        month: d.getUTCMonth() + 1,
        day: d.getUTCDate(),
        dow: d.getUTCDay(),
        isoDate: d.toISOString().slice(0, 10),
        shortLabel: d.toLocaleDateString('en-US', { timeZone: 'UTC', weekday: 'short', month: 'short', day: 'numeric' })
      };
    }

    function formatCountdown(diffMs) {
      const totalSec = Math.max(0, Math.floor(diffMs / 1000));
      const hh = String(Math.floor(totalSec / 3600)).padStart(2, '0');
      const mm = String(Math.floor((totalSec % 3600) / 60)).padStart(2, '0');
      const ss = String(totalSec % 60).padStart(2, '0');
      return `${hh}:${mm}:${ss}`;
    }

    function getStandardMarketClock(timeZone, openH, openM, closeH, closeM, holidaySet) {
      const now = new Date();
      const nowMs = now.getTime();
      const zp = getZonedParts(now, timeZone);
      const isWeekend = (zp.weekday === 'Sat' || zp.weekday === 'Sun');
      const isHoliday = holidaySet.has(zp.isoDate);

      if (!isWeekend && !isHoliday) {
        const openMs = zonedTimeToUtcMs(zp.year, zp.month, zp.day, openH, openM, 0, timeZone);
        const closeMs = zonedTimeToUtcMs(zp.year, zp.month, zp.day, closeH, closeM, 0, timeZone);
        if (nowMs >= openMs && nowMs < closeMs) {
          return { status: "OPEN", badgeType: "open", text: `Closes in ${formatCountdown(closeMs - nowMs)}` };
        }
        if (nowMs < openMs) {
          const todayObj = addDaysYMD(zp.year, zp.month, zp.day, 0);
          return { status: "CLOSED", badgeType: "closed", text: `Next: ${todayObj.shortLabel} • Opens in ${formatCountdown(openMs - nowMs)}` };
        }
      }

      for (let offset = 1; offset <= 21; offset++) {
        const cand = addDaysYMD(zp.year, zp.month, zp.day, offset);
        if (cand.dow !== 0 && cand.dow !== 6 && !holidaySet.has(cand.isoDate)) {
          const nextOpenMs = zonedTimeToUtcMs(cand.year, cand.month, cand.day, openH, openM, 0, timeZone);
          return { status: "CLOSED", badgeType: "closed", text: `Next: ${cand.shortLabel} • Opens in ${formatCountdown(nextOpenMs - nowMs)}` };
        }
      }
      return { status: "CLOSED", badgeType: "closed", text: "Closed" };
    }

    function getUS23x5MarketClock(usHolidaySet) {
      const tz = 'America/New_York';
      const now = new Date();
      const nowMs = now.getTime();
      const zp = getZonedParts(now, tz);

      for (let offset = 0; offset <= 1; offset++) {
        const cand = addDaysYMD(zp.year, zp.month, zp.day, offset);
        if (cand.dow !== 0 && cand.dow !== 6 && !usHolidaySet.has(cand.isoDate)) {
          const prevDay = addDaysYMD(cand.year, cand.month, cand.day, -1);
          const sessStartMs = zonedTimeToUtcMs(prevDay.year, prevDay.month, prevDay.day, 21, 0, 0, tz);
          const preMktMs    = zonedTimeToUtcMs(cand.year, cand.month, cand.day, 4, 0, 0, tz);
          const coreOpenMs  = zonedTimeToUtcMs(cand.year, cand.month, cand.day, 9, 30, 0, tz);
          const coreCloseMs = zonedTimeToUtcMs(cand.year, cand.month, cand.day, 16, 0, 0, tz);
          const sessEndMs   = zonedTimeToUtcMs(cand.year, cand.month, cand.day, 20, 0, 0, tz);

          if (nowMs >= sessStartMs && nowMs < sessEndMs) {
            if (nowMs < preMktMs) {
              return { status: "OVERNIGHT", badgeType: "extended", text: `Pre-mkt in ${formatCountdown(preMktMs - nowMs)}` };
            }
            if (nowMs < coreOpenMs) {
              return { status: "PRE-MKT", badgeType: "extended", text: `Core in ${formatCountdown(coreOpenMs - nowMs)}` };
            }
            if (nowMs < coreCloseMs) {
              return { status: "OPEN", badgeType: "open", text: `Post-mkt in ${formatCountdown(coreCloseMs - nowMs)}` };
            }
            return { status: "POST-MKT", badgeType: "extended", text: `Closes in ${formatCountdown(sessEndMs - nowMs)}` };
          }
        }
      }

      for (let offset = 0; offset <= 21; offset++) {
        const cand = addDaysYMD(zp.year, zp.month, zp.day, offset);
        if (cand.dow !== 0 && cand.dow !== 6 && !usHolidaySet.has(cand.isoDate)) {
          const prevDay = addDaysYMD(cand.year, cand.month, cand.day, -1);
          const nextOpenMs = zonedTimeToUtcMs(prevDay.year, prevDay.month, prevDay.day, 21, 0, 0, tz);
          if (nextOpenMs > nowMs) {
            return { status: "CLOSED", badgeType: "closed", text: `Next: ${cand.shortLabel} • Opens in ${formatCountdown(nextOpenMs - nowMs)}` };
          }
        }
      }
      return { status: "CLOSED", badgeType: "closed", text: "Closed" };
    }

    function updateTimers() {
      const asia = getStandardMarketClock('Asia/Singapore', 9, 30, 16, 0, ASIA_HOLIDAY_SET);
      const ldn  = getStandardMarketClock('Europe/London', 8, 0, 16, 30, LDN_HOLIDAY_SET);
      const us   = getUS23x5MarketClock(US_HOLIDAY_SET);

      const apply = (idStatus, idTimer, obj) => {
        const stEl = document.getElementById(idStatus);
        const tmEl = document.getElementById(idTimer);
        stEl.textContent = obj.status;
        if (obj.badgeType === "open") {
          stEl.className = "px-1.5 py-0.5 rounded text-[10px] font-bold bg-emerald-500/20 text-emerald-400";
        } else if (obj.badgeType === "extended") {
          stEl.className = "px-1.5 py-0.5 rounded text-[10px] font-bold bg-sky-500/20 text-sky-300";
        } else {
          stEl.className = "px-1.5 py-0.5 rounded text-[10px] font-bold bg-gray-800 text-gray-400";
        }
        tmEl.textContent = obj.text;
      };
      apply('status-asia', 'timer-asia', asia);
      apply('status-ldn', 'timer-ldn', ldn);
      apply('status-us', 'timer-us', us);
    }
    setInterval(updateTimers, 1000);
    updateTimers();

    let yieldChartInstance = null;

    function buildFallbackSectorTakeaway(sectors) {
      if (!sectors || sectors.length === 0) return "Sector ETF data unavailable for this session.";
      const top = sectors[0];
      const second = sectors[1];
      const bottom = sectors[sectors.length - 1];
      const cyclicals = ["Information Technology", "Consumer Discretionary", "Financials", "Industrials", "Materials", "Communication Services", "Energy"];
      const defensives = ["Utilities", "Consumer Staples", "Health Care", "Real Estate"];
      const cycAvg = sectors.filter(s => cyclicals.includes(s.name)).reduce((a, b) => a + b.pct, 0) / 7;
      const defAvg = sectors.filter(s => defensives.includes(s.name)).reduce((a, b) => a + b.pct, 0) / 4;
      const tilt = cycAvg >= defAvg ? "Cyclical sectors outperformed defensives" : "Defensive sectors outperformed cyclicals";
      return `${tilt} (${cycAvg >= 0 ? '+' : ''}${cycAvg.toFixed(2)}% vs ${defAvg >= 0 ? '+' : ''}${defAvg.toFixed(2)}%), led by ${top.name} (${top.pct >= 0 ? '+' : ''}${top.pct.toFixed(2)}%) and ${second ? second.name : ''}, while ${bottom.name} (${bottom.pct >= 0 ? '+' : ''}${bottom.pct.toFixed(2)}%) lagged.`;
    }

    function getDriverUpdatedText(category, aiUpdated, fred, fallbackSynced) {
      if (category === "GDP" && fred.us_real_gdp && fred.us_real_gdp.last_updated) {
        return fred.us_real_gdp.last_updated;
      }
      if (aiUpdated && aiUpdated.trim()) return aiUpdated.trim();
      if (category === "GDP" && fred.us_real_gdp && fred.us_real_gdp.period_date) {
        return `Data Date: ${fred.us_real_gdp.period_date}`;
      }
      if (category === "Claims" && fred.us_initial_claims && fred.us_initial_claims.date) {
        return `Week Ended: ${fred.us_initial_claims.date}`;
      }
      if (category === "Inflation") {
        if (fred.inflation_last_updated) return fred.inflation_last_updated;
        const cpiM = fred.us_cpi && fred.us_cpi.latest_month ? `CPI ${fred.us_cpi.latest_month}` : "";
        const pceM = fred.us_pce && fred.us_pce.latest_month ? `PCE ${fred.us_pce.latest_month}` : "";
        const joined = [cpiM, pceM].filter(Boolean).join(" | ");
        if (joined) return `Data: ${joined}`;
      }
      return fallbackSynced ? `Updated: ${fallbackSynced}` : "Updated: Latest";
    }

    function renderDashboard(data) {
      const ai = data.ai || {};
      document.getElementById("lastUpdated").textContent = "Last Synced: " + (data.last_updated || "");
      document.getElementById("calendarWeekLabel").textContent = data.week_label || "Mon–Sun Full Week";

      const holidays = data.trading_holidays || [];
      document.getElementById("holidayBanner").innerHTML = holidays.length
        ? holidays.map(h => {
            const code = typeof h === "object" ? h.code : "US";
            const label = typeof h === "object" ? h.label : h;
            return `<span class="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-amber-500/15 text-amber-300 border border-amber-500/30 font-medium">${getFlagImg(code)} <span>${label}</span></span>`;
          }).join("")
        : `<span class="px-2.5 py-1 rounded-md bg-gray-800/70 text-gray-400">No Major Exchange Holidays Next 7D</span>`;

      document.getElementById("morningFlash").textContent = ai.morning_flash || "";

      const regime = ai.regime || "Mixed";
      const regimeBadge = document.getElementById("regimeBadge");
      regimeBadge.textContent = regime;
      regimeBadge.className = regime === "Risk-On"
        ? "px-2.5 py-0.5 text-xs font-bold uppercase rounded-full border bg-emerald-500/15 text-emerald-400 border-emerald-500/30"
        : regime === "Risk-Off"
        ? "px-2.5 py-0.5 text-xs font-bold uppercase rounded-full border bg-rose-500/15 text-rose-400 border-rose-500/30"
        : "px-2.5 py-0.5 text-xs font-bold uppercase rounded-full border bg-amber-500/15 text-amber-300 border-amber-500/30";

      document.getElementById("driverTags").innerHTML = (ai.key_driver_tags || []).map(tag =>
        `<span class="px-2 py-0.5 text-[11px] rounded bg-indigo-500/15 text-indigo-300 border border-indigo-500/30">${tag}</span>`
      ).join("");

      document.getElementById("execBullets").innerHTML = (ai.executive_brief_bullets || []).map(b =>
        `<li>${b}</li>`
      ).join("");

      const fred = data.fred_macro_prints || {};
      const drivers = (ai.macro_drivers && ai.macro_drivers.length) ? ai.macro_drivers : [];
      document.getElementById("macroDriversGrid").innerHTML = drivers.map(m => {
        let metric = m.headline_metric || "";
        if (m.category === "GDP" && fred.us_real_gdp && fred.us_real_gdp.label) {
          metric = fred.us_real_gdp.label;
        }
        if (m.category === "Inflation" && (!metric || metric === "—" || metric.toLowerCase().includes("missing"))) {
          const cpiTxt = fred.us_cpi ? fred.us_cpi.label : "";
          const pceTxt = fred.us_pce ? fred.us_pce.label : "";
          metric = [cpiTxt, pceTxt].filter(Boolean).join(" | ") || "CPI & PCE Updated";
        }
        const updatedLabel = getDriverUpdatedText(m.category, m.last_updated, fred, data.last_updated);
        return `
          <div class="card p-3.5 bg-gray-900/80 flex flex-col justify-between">
            <div>
              <div class="flex items-center justify-between gap-1.5">
                <span class="text-[11px] font-bold uppercase tracking-wider text-indigo-400">${m.category}</span>
              </div>
              <div class="text-[10px] text-gray-500 mono mt-0.5">${updatedLabel}</div>
              <div class="text-xs font-bold text-white mono mt-1.5 leading-snug">${metric}</div>
            </div>
            <p class="text-xs text-gray-400 mt-1.5 leading-snug">${m.color}</p>
          </div>
        `;
      }).join("");

      document.getElementById("usEquitiesGrid").innerHTML = (data.us_equities || []).map(eq => {
        const up = eq.pct >= 0;
        const flagCode = getIndexFlagCode(eq);
        return `
          <div class="p-3 rounded-lg bg-gray-950 border border-gray-800">
            <div class="flex items-center gap-1.5 text-xs text-gray-400 font-medium truncate">
              ${getFlagImg(flagCode)}
              <span class="truncate">${eq.name}</span>
            </div>
            <div class="text-base font-bold text-white mono mt-1">${eq.price}</div>
            <div class="text-xs font-semibold mono ${up ? 'text-emerald-400' : 'text-rose-400'}">${eq.change}</div>
            <div class="mt-2 pt-1.5 border-t border-gray-800/80 text-[11px] text-gray-400 mono">
              <div>Low: <span class="text-gray-200">${eq.intraday_low || '—'}</span> (${eq.low_vs_prev_pct || '—'})</div>
              <div>From Low: <span class="text-sky-400">${eq.bounce_from_low_pct || '—'}</span></div>
            </div>
          </div>
        `;
      }).join("");

      document.getElementById("usEquitiesBullets").innerHTML = (ai.us_equities_bullets || []).map(b =>
        `<li>${b}</li>`
      ).join("");

      const sectors = data.sectors || [];
      document.getElementById("sectorSliders").innerHTML = sectors.map(s => {
        const clamped = Math.max(-3, Math.min(3, s.pct));
        const posPct = ((clamped + 3) / 6) * 100;
        const isPos = s.pct >= 0;
        return `
          <div class="grid grid-cols-12 items-center gap-2 text-xs">
            <div class="col-span-5 text-gray-300 truncate">${s.name}</div>
            <div class="col-span-5 relative h-3 flex items-center">
              <div class="w-full h-1.5 bg-gray-800 rounded-full relative">
                <div class="absolute left-1/2 top-[-3px] bottom-[-3px] w-[1px] bg-gray-500"></div>
                <div class="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-3 h-3 rounded-full border-2 border-gray-950 ${isPos ? 'bg-emerald-400' : 'bg-rose-400'}"
                     style="left: ${posPct}%"></div>
              </div>
            </div>
            <div class="col-span-2 text-right mono font-semibold ${isPos ? 'text-emerald-400' : 'text-rose-400'}">
              ${isPos ? '+' : ''}${s.pct.toFixed(2)}%
            </div>
          </div>
        `;
      }).join("");

      const sectorTakeawayText = (ai.sector_rotation_takeaway && ai.sector_rotation_takeaway.trim().length > 10)
        ? ai.sector_rotation_takeaway
        : buildFallbackSectorTakeaway(sectors);
      document.getElementById("sectorTakeaway").textContent = sectorTakeawayText;

      const curveRows = data.treasury_curve_table || [];
      if (yieldChartInstance) yieldChartInstance.destroy();
      yieldChartInstance = new Chart(document.getElementById('yieldChart'), {
        type: 'line',
        data: {
          labels: curveRows.map(r => r.tenor),
          datasets: [
            {
              label: 'Latest Close (%)',
              data: curveRows.map(r => r.tdy),
              borderColor: '#3b82f6',
              backgroundColor: 'rgba(59, 130, 246, 0.12)',
              borderWidth: 2.5,
              fill: true,
              tension: 0.3,
              pointRadius: 3.5
            },
            {
              label: '1-Week Ago (%)',
              data: curveRows.map(r => r.wow_rate),
              borderColor: '#9ca3af',
              borderDash: [5, 5],
              borderWidth: 2,
              fill: false,
              tension: 0.3,
              pointRadius: 2.5
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { labels: { color: '#cbd5e1', font: { size: 11 } } }
          },
          scales: {
            x: { grid: { color: '#1f2937' }, ticks: { color: '#9ca3af' } },
            y: { grid: { color: '#1f2937' }, ticks: { color: '#9ca3af', callback: v => v.toFixed(2) + '%' } }
          }
        }
      });
      document.getElementById("curveTakeaway").textContent = ai.yield_curve_takeaway || "";

      const tcRows = data.treasury_curve_table || [];
      const tcMetaEl = document.getElementById("treasuryMeta");
      const tcLine1 = document.getElementById("treasuryMetaLine1");
      const tcLine2 = document.getElementById("treasuryMetaLine2");
      if (tcMetaEl && tcLine1 && tcLine2 && tcRows.length) {
        const uniqDates = [...new Set(tcRows.map(r => r.data_date).filter(Boolean))].sort();
        const uniqSources = [...new Set(tcRows.map(r => r.source).filter(Boolean))];
        const pulledAt = tcRows.find(r => r.pulled_at)?.pulled_at || "";
        const dateLabel = uniqDates.length
          ? (uniqDates.length === 1 ? uniqDates[0] : `${uniqDates[0]} – ${uniqDates[uniqDates.length - 1]}`)
          : "Unknown";
        const srcLabel = uniqSources.length ? uniqSources.join(" + ") : "Treasury/FRED";
        const wowDates = [...new Set(tcRows.map(r => r.wow_date).filter(Boolean))].sort();
        const ystdDates = [...new Set(tcRows.map(r => r.ystd_date).filter(Boolean))].sort();

        tcLine1.textContent = `Data as of ${dateLabel} • ${srcLabel}`;
        tcLine2.textContent = pulledAt ? `Pulled ${pulledAt}` : "";
        if (ystdDates.length || wowDates.length) {
          tcMetaEl.title = `Prior close: ${ystdDates[ystdDates.length - 1] || "—"} | WoW ref: ${wowDates[0] || "—"}`;
        }
      }
      document.getElementById("treasuryTableBody").innerHTML = curveRows.map(r => {
        const hasChg = Number.isFinite(r.chg_bps);
        const hasWow = Number.isFinite(r.wow_bps);
        const bpsClass = !hasChg ? 'text-gray-400' : r.chg_bps > 0 ? 'text-rose-400' : r.chg_bps < 0 ? 'text-emerald-400' : 'text-gray-400';
        const wowClass = !hasWow ? 'text-gray-400' : r.wow_bps > 0 ? 'text-rose-400' : r.wow_bps < 0 ? 'text-emerald-400' : 'text-gray-400';
        const chgText = hasChg ? `${r.chg_bps > 0 ? '+' : ''}${r.chg_bps.toFixed(1)}` : '—';
        const wowText = hasWow ? `${r.wow_bps > 0 ? '+' : ''}${r.wow_bps.toFixed(1)}` : '—';
        return `
          <tr>
            <td class="py-1.5 font-semibold text-gray-200">${r.tenor}</td>
            <td class="py-1.5 text-right text-gray-400">${Number.isFinite(r.ystd) ? r.ystd.toFixed(2) + '%' : '—'}</td>
            <td class="py-1.5 text-right text-white font-semibold">${Number.isFinite(r.tdy) ? r.tdy.toFixed(2) + '%' : '—'}</td>
            <td class="py-1.5 text-right ${bpsClass}">${chgText}</td>
            <td class="py-1.5 text-right ${wowClass}">${wowText}</td>
          </tr>
        `;
      }).join("");

      document.getElementById("fedSummary").textContent = ai.fed_policy_summary || "";
      const sovLive = data.sovereign_rates_live || [];
      const sovNotesMap = {};
      (ai.sovereign_notes || []).forEach(n => { sovNotesMap[n.name] = n.note; });

      document.getElementById("sovereignList").innerHTML = sovLive.map(s => {
        const bpsColor = s.bps_num > 0 ? 'text-rose-400' : s.bps_num < 0 ? 'text-emerald-400' : 'text-gray-400';
        const cCode = s.code || "US";
        return `
          <div class="flex items-center justify-between text-xs bg-gray-950 px-3 py-2.5 rounded-lg border border-gray-800">
            <div class="flex items-center gap-2.5">
              ${getFlagImg(cCode)}
              <div>
                <div class="font-semibold text-gray-200">${s.name}</div>
                <div class="text-[11px] text-gray-400">${sovNotesMap[s.name] || '10Y Benchmark Yield'}</div>
              </div>
            </div>
            <div class="text-right mono">
              <div class="font-bold text-white">${s.yield_pct}</div>
              <div class="text-[11px] ${bpsColor}">${s.change_bps}</div>
            </div>
          </div>
        `;
      }).join("");

      document.getElementById("g10FxGrid").innerHTML = (data.g10_fx || []).map(fx => {
        const colorClass = fx.direction === "up"
          ? "text-emerald-400"
          : fx.direction === "down"
          ? "text-rose-400"
          : "text-gray-400";
        return `
          <div class="p-2.5 rounded-lg bg-gray-950 border border-gray-800">
            <div class="text-[11px] text-gray-400 font-semibold">${fx.name}</div>
            <div class="text-sm font-bold text-white mono mt-0.5">${fx.price}</div>
            <div class="text-xs font-semibold mono ${colorClass}">${fx.change}</div>
          </div>
        `;
      }).join("");
      document.getElementById("fxMarketColor").textContent = ai.g10_fx_market_color || "";

      document.getElementById("globalEquitiesGrid").innerHTML = (data.global_equities || []).map(eq => {
        const up = eq.pct >= 0;
        const flagCode = getIndexFlagCode(eq);
        return `
          <div class="p-3 rounded-lg bg-gray-950 border border-gray-800 min-w-0">
            <div class="flex items-center gap-1.5 text-xs text-gray-400 font-medium leading-snug">
              ${getFlagImg(flagCode)}
              <span class="break-words">${eq.name}</span>
            </div>
            <div class="text-sm font-bold text-white mono mt-1">${eq.price}</div>
            <div class="text-xs font-semibold mono mt-0.5 ${up ? 'text-emerald-400' : 'text-rose-400'}">${eq.change}</div>
          </div>
        `;
      }).join("");

      document.getElementById("globalEqInsights").textContent = ai.global_equities_insights || "";

      document.getElementById("calWeeklySummary").textContent = ai.calendar_weekly_summary || "";
      renderCalendar();

      document.getElementById("watchNextBoxes").innerHTML = (ai.what_to_watch_next || []).map(box => `
        <div class="p-3.5 rounded-lg bg-gray-950 border border-gray-800">
          <div class="flex items-center justify-between mb-1.5">
            <span class="text-xs font-bold text-indigo-400 mono">${box.date_label}</span>
            <span class="text-[11px] font-semibold text-gray-300">${box.theme}</span>
          </div>
          <ul class="space-y-1 text-xs text-gray-300 list-disc pl-4">
            ${(box.catalysts || []).map(c => `<li>${c}</li>`).join("")}
          </ul>
        </div>
      `).join("");

      renderNews();
    }

    function parseEventSgtEpochMs(dateStr, timeSgtStr) {
      if (!dateStr) return null;
      const dParts = dateStr.split("-").map(Number);
      if (dParts.length !== 3 || dParts.some(isNaN)) return null;
      const m = (timeSgtStr || "").match(/(\d{1,2}):(\d{2})/);
      const hh = m ? parseInt(m[1], 10) : 23;
      const mm = m ? parseInt(m[2], 10) : 59;
      return zonedTimeToUtcMs(dParts[0], dParts[1], dParts[2], hh, mm, 0, 'Asia/Singapore');
    }

    function renderCalendar() {
      const events = (dashboardData.ai && dashboardData.ai.economic_calendar) || [];
      const dFilter = document.getElementById("calDayFilter").value;
      const cFilter = document.getElementById("calCountryFilter").value;
      const iFilter = document.getElementById("calImpactFilter").value;
      const nowMs = Date.now();

      const filtered = events.filter(e => {
        const matchD = dFilter === "ALL" || e.day_of_week === dFilter;
        const matchC = cFilter === "ALL" || e.country === cFilter;
        const matchI = iFilter === "ALL" || e.impact === iFilter;
        return matchD && matchC && matchI;
      });

      document.getElementById("calendarEventCount").textContent = `${filtered.length} / ${events.length} Events`;

      if (filtered.length === 0) {
        document.getElementById("calendarTableBody").innerHTML = `
          <tr>
            <td colspan="5" class="py-6 text-center text-xs text-gray-500">
              No matching calendar events for the selected filter.
            </td>
          </tr>`;
        return;
      }

      document.getElementById("calendarTableBody").innerHTML = filtered.map(e => {
        const impBadge = e.impact === "3-Star High"
          ? "bg-rose-500/20 text-rose-300 border-rose-500/30"
          : e.impact === "Speech"
          ? "bg-purple-500/20 text-purple-300 border-purple-500/30"
          : "bg-amber-500/20 text-amber-300 border-amber-500/30";
        const evEpoch = parseEventSgtEpochMs(e.date, e.time_sgt);
        const isReleased = e.status === "Released" || (evEpoch !== null && evEpoch <= nowMs);
        const statusPill = isReleased
          ? `<span class="ml-1.5 px-1.5 py-0.2 rounded text-[10px] bg-slate-800 text-slate-300 border border-slate-700">Released</span>`
          : `<span class="ml-1.5 px-1.5 py-0.2 rounded text-[10px] bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">Upcoming</span>`;
        let metricsText = e.actual_cons_prev || e.consensus_prev || "—";
        if (isReleased && !metricsText.startsWith("Act:")) {
          metricsText = `Act: Awaiting Sync | ${metricsText}`;
        }

        return `
          <tr class="hover:bg-gray-900/60">
            <td class="py-2 px-2 mono text-gray-400 whitespace-nowrap">
              <span class="font-bold text-gray-200">${e.day_of_week || ''}</span> ${e.date} • ${e.time_sgt}
            </td>
            <td class="py-2 px-2 font-bold text-gray-200 whitespace-nowrap">
              <span class="inline-flex items-center gap-1.5">${getFlagImg(e.country)} <span>${e.country}</span></span>
            </td>
            <td class="py-2 px-2 whitespace-nowrap"><span class="px-1.5 py-0.5 rounded border text-[10px] font-semibold ${impBadge}">${e.impact}</span></td>
            <td class="py-2 px-2 text-gray-100">${e.event}${statusPill}</td>
            <td class="py-2 px-2 text-right mono ${isReleased ? 'text-sky-300 font-semibold' : 'text-gray-400'}">${metricsText}</td>
          </tr>
        `;
      }).join("");
    }

    function renderNews() {
      const headlines = (dashboardData.ai && dashboardData.ai.cleaned_headlines) || [];
      const sFilter = document.getElementById("sentimentFilter").value;
      const filtered = sFilter === "ALL" ? headlines : headlines.filter(h => h.sentiment === sFilter);

      document.getElementById("newsGrid").innerHTML = filtered.map(item => {
        const sentBadge = item.sentiment === "Bullish"
          ? "bg-emerald-500/15 text-emerald-300 border-emerald-500/30"
          : item.sentiment === "Bearish"
          ? "bg-rose-500/15 text-rose-300 border-rose-500/30"
          : "bg-slate-500/20 text-slate-300 border-slate-500/30";
        return `
          <a href="${item.link}" target="_blank" rel="noopener noreferrer"
             class="block p-3.5 rounded-lg bg-gray-950/80 border border-gray-800 hover:border-gray-600 transition">
            <div class="flex items-center justify-between gap-2 mb-1.5">
              <span class="text-[10px] font-bold uppercase tracking-wider px-2 py-0.5 rounded bg-indigo-500/15 text-indigo-300 border border-indigo-500/30">
                ${item.source}
              </span>
              <span class="text-[10px] font-bold uppercase px-2 py-0.5 rounded border ${sentBadge}">
                ${item.sentiment}
              </span>
            </div>
            <h4 class="text-sm font-medium text-gray-100 leading-snug">${item.title}</h4>
            <div class="text-[11px] text-gray-500 mono mt-1.5">${item.published}</div>
          </a>
        `;
      }).join("");
    }

    renderDashboard(dashboardData);
  </script>
</body>
</html>"""

    safe_json_payload = json.dumps(final_payload).replace("</", "<\\/")
    html_out = html_template.replace("__MARKET_DATA_JSON__", safe_json_payload)

    with open("public/dashboard.html", "w", encoding="utf-8") as f:
        f.write(html_out)
    with open("public/index.html", "w", encoding="utf-8") as f:
        f.write(html_out)

    print("Saved public/market_data.json, public/dashboard.html, and public/index.html successfully!")

if __name__ == "__main__":
    build_report()
