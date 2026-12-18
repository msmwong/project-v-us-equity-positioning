"""Configuration constants, tickers, cohort definitions, and thresholds for US Equity Positioning Tracker."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
STATE_DIR = DATA_DIR / "state"
PREVIEWS_DIR = PROCESSED_DIR / "email_previews"
DIST_DIR = PROJECT_ROOT / "dist"
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

DASHBOARD_PAYLOAD_PATH = PROCESSED_DIR / "dashboard_payload.json"
POSITIONING_CSV_PATH = PROCESSED_DIR / "us_equity_positioning_daily.csv"
DASHBOARD_HTML_PATH = DIST_DIR / "us_equity_positioning_dashboard.html"
POSITIONING_STATE_PATH = STATE_DIR / "positioning_state.json"
ALERT_HISTORY_PATH = STATE_DIR / "alert_history.json"

DEFAULT_TIMEZONE = "Asia/Hong_Kong"
DEFAULT_RECIPIENT_EMAIL = os.environ.get("ALERT_TO_EMAIL", "")

# Historical window: fetch from 2007-01-01 so all rolling models warm up cleanly before 2010-01-04
DATA_FETCH_START = "2007-01-01"
POSITIONING_START_DATE = "2010-01-04"  # Unified post-GFC positioning history anchor
BACKTEST_WARMUP_DAYS = 252  # 1-year strictly causal warmup before strategy evaluation
TX_COST_BPS = 5.0  # 5 bps one-way transaction cost on tactical turnover
TX_COST_RATE = TX_COST_BPS / 10_000.0
IS_OOS_SPLIT_RATIO = 0.70  # 70/30 In-Sample / Out-of-Sample validation

# Crowding Regime Thresholds (Standard Deviations)
CROWDED_LONG_THRESHOLD = 1.50
AMBER_LONG_THRESHOLD = 1.25
AMBER_SHORT_THRESHOLD = -1.25
CROWDED_SHORT_THRESHOLD = -1.50
MOMENTUM_ALERT_THRESHOLD = 1.00  # 1M (20-trading-day) Z-score shift alert trigger

# Strict causal publication lags (calendar days)
CFTC_PUBLICATION_LAG_DAYS = 3     # Tuesday snapshot -> published Friday 3:30 PM ET
FINRA_PUBLICATION_LAG_DAYS = 25   # Month-end balance -> published ~3rd/4th week of following month

# Systematic AUM assumptions (USD Billions) for 5-day flow scenario estimates
CTA_US_EQUITY_AUM_BN = 350.0
VOL_CONTROL_US_EQUITY_AUM_BN = 450.0
RISK_PARITY_US_EQUITY_AUM_BN = 200.0

# Core Yahoo Finance Tickers
CORE_YAHOO_TICKERS: List[str] = [
    "^GSPC",  # S&P 500 Index (display & forward return benchmark)
    "^NDX",   # Nasdaq-100 Index (forward return study after positioning washouts)
    "SPY",    # SPDR S&P 500 ETF (execution & calendar anchor)
    "QQQ",    # Invesco QQQ Nasdaq-100 ETF
    "IWM",    # iShares Russell 2000 Small-Cap ETF
    "TLT",    # iShares 20+ Year Treasury Bond ETF
    "IEF",    # iShares 7-10 Year Treasury Bond ETF
    "HYG",    # iShares High Yield Corporate Bond ETF
    "LQD",    # iShares Investment Grade Corporate Bond ETF
    "QAI",    # IQ Hedge Multi-Strategy Tracker ETF (HF beta proxy since 2009)
    # Leveraged Long & Inverse ETFs (Retail / Speculative positioning proxy)
    "SSO",    # ProShares Ultra S&P500 (2x, since 2006)
    "SDS",    # ProShares UltraShort S&P500 (-2x, since 2006)
    "QLD",    # ProShares Ultra QQQ (2x, since 2006)
    "QID",    # ProShares UltraShort QQQ (-2x, since 2006)
    "TQQQ",   # ProShares UltraPro QQQ (3x, since 2010)
    "SQQQ",   # ProShares UltraPro Short QQQ (-3x, since 2010)
    "UPRO",   # ProShares UltraPro S&P500 (3x, since 2009)
    "SPXU",   # ProShares UltraPro Short S&P500 (-3x, since 2009)
]

# US Equity Style, Factor & Sector Crowding Grid Universe (18 sleeves)
SECTOR_STYLE_UNIVERSE: List[Dict[str, str]] = [
    # Styles & Factors
    {"ticker": "QUAL", "name": "US Quality", "group": "Factor / Style"},
    {"ticker": "MTUM", "name": "US Momentum", "group": "Factor / Style"},
    {"ticker": "VLUE", "name": "US Value Factor", "group": "Factor / Style"},
    {"ticker": "USMV", "name": "US Min Volatility", "group": "Factor / Style"},
    {"ticker": "IWF",  "name": "US Large Growth", "group": "Factor / Style"},
    {"ticker": "IWD",  "name": "US Large Value", "group": "Factor / Style"},
    {"ticker": "RSP",  "name": "S&P 500 Equal Weight", "group": "Factor / Style"},
    {"ticker": "IWM",  "name": "US Small Cap (R2K)", "group": "Factor / Style"},
    # Sectors & Key Themes
    {"ticker": "XLK",  "name": "Technology", "group": "Sector"},
    {"ticker": "SMH",  "name": "Semiconductors", "group": "Sector"},
    {"ticker": "XLF",  "name": "Financials", "group": "Sector"},
    {"ticker": "XLY",  "name": "Consumer Discretionary", "group": "Sector"},
    {"ticker": "XLP",  "name": "Consumer Staples", "group": "Sector"},
    {"ticker": "XLU",  "name": "Utilities", "group": "Sector"},
    {"ticker": "XLV",  "name": "Health Care", "group": "Sector"},
    {"ticker": "XLI",  "name": "Industrials", "group": "Sector"},
    {"ticker": "XLE",  "name": "Energy", "group": "Sector"},
    {"ticker": "XLB",  "name": "Materials", "group": "Sector"},
]

ALL_YAHOO_TICKERS: List[str] = list(
    dict.fromkeys(CORE_YAHOO_TICKERS + [s["ticker"] for s in SECTOR_STYLE_UNIVERSE])
)

# CFTC Traders in Financial Futures (TFF) Contracts — Socrata API gpe5-46if
CFTC_TFF_ENDPOINT = "https://publicreporting.cftc.gov/resource/gpe5-46if.json"
CFTC_CONTRACTS: Dict[str, Dict[str, object]] = {
    "ES": {"code": "13874A", "name": "E-mini S&P 500", "weight": 0.60},
    "NQ": {"code": "209742", "name": "E-mini Nasdaq-100", "weight": 0.25},
    "RTY": {"code": "239742", "name": "E-mini Russell 2000", "weight": 0.15},
}

# CBOE Daily Volatility & Skew CSVs
CBOE_URLS: Dict[str, str] = {
    "VIX": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv",
    "VIX3M": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX3M_History.csv",
    "SKEW": "https://cdn.cboe.com/api/global/us_indices/daily_prices/SKEW_History.csv",
}

# FINRA Monthly Margin Statistics Excel
FINRA_MARGIN_URL = "https://www.finra.org/sites/default/files/2021-03/margin-statistics.xlsx"


@dataclass(frozen=True)
class CohortSpec:
    """Metadata and volume weight for each disaggregated US equity investor cohort."""

    id: str
    name: str
    short_name: str
    investor_category: str  # Institutional, Individual, Mixed
    investor_type: str      # Speculative, Systematic, Real Money, Passive, Retail
    weight: float
    color: str
    description: str


COHORT_SPECS: Tuple[CohortSpec, ...] = (
    CohortSpec(
        id="CTA_TREND",
        name="Systematic — CTAs (Trend Followers)",
        short_name="CTAs",
        investor_category="Institutional",
        investor_type="Speculative / Systematic",
        weight=0.22,
        color="#8B5CF6",
        description=(
            "Multi-horizon EWMA & breakout trend replication across SPY, QQQ, and IWM "
            "scaled inversely by realized volatility to a 10% annualized risk budget."
        ),
    ),
    CohortSpec(
        id="VOL_CONTROL",
        name="Systematic — Vol Control & Risk Parity",
        short_name="Vol Ctrl & RP",
        investor_category="Institutional",
        investor_type="Systematic",
        weight=0.18,
        color="#06B6D4",
        description=(
            "Equal-weighted blend of 1M (20d) and 3M (63d) 10% target-volatility equity sleeves "
            "combined with equity-vs-Treasury inverse-volatility Risk Parity weight."
        ),
    ),
    CohortSpec(
        id="HF_SPEC",
        name="Hedge Funds — L/S Equity Beta & Risk Appetite",
        short_name="Hedge Funds",
        investor_category="Institutional",
        investor_type="Speculative",
        weight=0.20,
        color="#F59E0B",
        description=(
            "Rolling 63d hedge-fund equity beta (QAI vs SPY), high-beta vs. defensive factor tilt "
            "(QQQ/XLP & IWM/USMV), and credit risk appetite (HYG/IEF) — free of CFTC futures basis-trade distortion."
        ),
    ),
    CohortSpec(
        id="OPTIONS_VOL",
        name="Options & Dealer Vol Positioning",
        short_name="Options & Vol",
        investor_category="Institutional",
        investor_type="Derivatives / Speculative",
        weight=0.15,
        color="#EC4899",
        description=(
            "CBOE VIX/VIX3M term-structure contango, inverted VIX vol-selling regime, "
            "CBOE SKEW tail demand, and proxy dealer gamma positioning."
        ),
    ),
    CohortSpec(
        id="REAL_MONEY",
        name="Real Money & Passive ETF Flows",
        short_name="Real Money / ETF",
        investor_category="Institutional",
        investor_type="Real Money & Passive",
        weight=0.15,
        color="#10B981",
        description=(
            "CFTC TFF Asset Managers net % of OI across ES/NQ/RTY (T+3 causal lag), "
            "signed dollar-volume ETF flow intensity (SPY/QQQ/IWM), and equity-vs-bond demand."
        ),
    ),
    CohortSpec(
        id="RETAIL_PROXY",
        name="Retail / Individual Investor Proxy",
        short_name="Retail Proxy",
        investor_category="Individual",
        investor_type="Retail",
        weight=0.10,
        color="#3B82F6",
        description=(
            "Leveraged-long vs. inverse ETF speculation ratio (SSO/QLD/TQQQ/UPRO vs SDS/QID/SQQQ/SPXU), "
            "FINRA margin debt growth & net credit (T+25 causal lag), and CFTC Non-Reportables."
        ),
    ),
)

COHORT_BY_ID: Dict[str, CohortSpec] = {c.id: c for c in COHORT_SPECS}
