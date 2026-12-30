# US Equity Positioning Tracker

A quantitative, strictly causal **US Equity Positioning Tracking & Crowding Analytics** platform built on 100% free public institutional datasets and first-principles systematic portfolio replication models (daily history from **January 2010 to present**).

## Overview

This framework tracks how systematic, speculative, institutional, and individual investors are positioned in US equities, standardizing every cohort onto a single comparable **Z-score (`σ`)** and **historical percentile (`0–100th`)** scale:

- **Combined US Equity Positioning Score (`σ`)**: Volume-weighted composite of 6 disaggregated investor cohorts (each capped at `±3.0σ` before aggregation to prevent single-cohort concentration, then re-standardized to unit variance).
- **Crowding Regimes**:
  - `≥ +1.50σ` — **Crowded Long** (elevated 0–3M left-tail pullback risk)
  - `+1.25σ to +1.50σ` — **Stretched Long (Amber Warning)**
  - `−1.25σ to +1.25σ` — **Neutral**
  - `−1.50σ to −1.25σ` — **Light / Unwinding (Amber Watch)**
  - `≤ −1.50σ` — **Crowded Short / Washed Out** (contrarian rebound / short-covering setup)
- **Strict Zero-Look-Ahead Causality**:
  - Lower-frequency feeds are shifted forward by their real-world publication lag (**CFTC TFF `+3 calendar days`** Tuesday→Friday; **FINRA Margin Debt `+25 calendar days`** post month-end).
  - Supports both **Point-in-Time (`PIT`)** expanding Z-scores (strictly zero look-ahead, used for all backtesting & conditional forward-return studies) and **Restated (`All`)** / **`5Y` Rolling** / **`2Y` Rolling** views.

## Data Sources & Disaggregated Investor Cohorts

| Cohort ID | Investor Group | Weight | Public Inputs & Quantitative Model |
|---|---:|---:|---|
| `CTA_TREND` | **Systematic — CTAs** | **22%** | Multi-horizon EWMA crossover (`10/30`, `20/60`, `50/120`, `50/200`) + 60D Donchian breakout across `SPY` (60%), `QQQ` (25%), `IWM` (15%), inverse-vol scaled to 10% annualized target (`% of AUM`). |
| `VOL_CONTROL` | **Systematic — Vol Control & Risk Parity** | **18%** | Equal-weighted blend of 1M (`20d`) and 3M (`63d`) 10% volatility-targeting equity sleeves (capped `15%–150%`) blended with inverse-vol Risk Parity equity weight vs. `IEF` & `TLT`. |
| `HF_SPEC` | **Hedge Funds — L/S Equity Beta & Risk Appetite** | **20%** | 63D Hedge Fund equity beta (`QAI` vs `SPY`), high-beta vs. defensive factor tilt (`QQQ/XLP`, `IWM/USMV`), and credit risk appetite (`HYG/IEF`) — avoiding CFTC futures basis-trade distortion. |
| `OPTIONS_VOL` | **Options & Dealer Vol Positioning** | **15%** | Official CBOE daily `VIX`/`VIX3M` term-structure contango, inverted `log(VIX)`, implied-vs-realized vol & spot-vs-20DMA dealer gamma proxy, and CBOE `SKEW` complacency. |
| `REAL_MONEY` | **Real Money & Passive ETF Flows** | **15%** | CFTC TFF **Asset Managers** net `% of OI` (`T+3d`) + broad US equity ETF signed dollar-volume flow intensity (`SPY`, `QQQ`, `IWM`) + `SPY/IEF` allocation drift. |
| `RETAIL_PROXY` | **Retail / Individual Investor Proxy** | **10%** | Leveraged long vs. inverse ETF speculation ratio (`SSO`/`QLD`/`UPRO`/`TQQQ` vs `SDS`/`QID`/`SPXU`/`SQQQ`) + official FINRA monthly Margin Debt impulse (`T+25d`) + CFTC **Non-Reportables** net `% of OI` (`T+3d`). |

## Interactive Dashboard & Automation

1. **Standalone HTML Dashboard** (`dist/us_equity_positioning_dashboard.html` & `dist/index.html`):
   - **Combined Positioning**: KPI strip, lookback switcher (`1M`–`ALL`), Z-score window switcher (`All`, `PIT`, `5Y`, `2Y`), SPX overlay, and 6-cohort contribution breakdown.
   - **−1.5σ Washout Study** (Combined view): table of every episode where the combined score first closes at or below `−1.5σ` (re-armed only after a recovery above `−0.75σ`), with SPX and NDX `+20/+40/+60/+80d` returns and max drawdown, plus fan-band event-study charts (`T−20` to `T+80`, 20–80th percentile band, median, latest episode and strongest past episode). Follows the active Z-score window.
   - **Disaggregated Cohorts**: Multi-line cohort overlay + investor metadata cards.
   - **Systematic & CFTC Flows**: 5-day CTA + 10% Vol-Control flow projections (`USD Bn`) across 7 SPX return scenarios (`−5%` to `+5%`), historical systematic allocations, and 52-week CFTC Leveraged Funds spec flow decomposition (`New Long`, `Closed Short`, `Closed Long`, `New Short`).
   - **US Sector & Style Crowding Grid**: Horizontal 0–100 percentile dot-plot + filterable cards with 63-day sparklines across 18 US equity factors & sectors (`QUAL`, `MTUM`, `VLUE`, `USMV`, `XLK`, `SMH`, `XLF`, etc.).
   - **Left-Tail Risk & Tactical Backtest**: Conditional 1M/3M SPX forward return & left-tail pullback distribution by PIT positioning bucket + strictly causal PIT tactical SPY risk-overlay backtest (5 bps one-way cost, 70/30 In-Sample / Out-of-Sample validation).
   - **Methodology & Data Audit**: Live source timestamps, causal lags, and alert dispatch log.
2. **Automated Email Briefings & Crowding Alerts**:
   - Weekly Monday `07:30 HKT` briefing (`.github/workflows/weekly_briefing.yml`)
   - Daily weekday `06:00 HKT` dashboard refresh, crowding threshold alerts (`±1.25σ`, `±1.50σ`, `±1.00σ` 1M momentum, tactical rebalance, or `±2.0σ` cohort extreme), and GitHub Pages deploy (`.github/workflows/daily_positioning.yml`).

## Quickstart

```bash
source .venv/bin/activate

# 1. Run full live pipeline (Yahoo Finance, CFTC TFF, CBOE, FINRA -> models -> backtest -> HTML dashboard)
eq-pos run --refresh

# 2. Rebuild dashboard from cached payload
eq-pos dashboard

# 3. Preview weekly briefing & crowding alert HTML emails locally (never sends)
eq-pos weekly --mode dry-run
eq-pos alert --mode dry-run --force

# 4. Run unit & zero-look-ahead causality test suite
pytest -v
```

## Directory Structure

```text
us-equity-positioning/
├── .github/workflows/
│   ├── daily_positioning.yml            # Weekday 06:00 HKT refresh, crowding alerts & GitHub Pages deploy
│   └── weekly_briefing.yml              # Monday 07:30 HKT weekly positioning briefing
├── data/
│   ├── raw/                             # Local cache (Yahoo CSVs, CFTC TFF JSON, CBOE CSVs, FINRA XLSX)
│   ├── processed/                       # dashboard_payload.json, us_equity_positioning_daily.csv, email previews
│   └── state/                           # Persisted positioning_state.json & alert_history.json
├── dist/
│   ├── us_equity_positioning_dashboard.html
│   └── index.html
├── src/equity_positioning/
│   ├── config.py                        # Universe, CFTC/CBOE/FINRA endpoints, thresholds, 6 cohort specs
│   ├── data_loader.py                   # Multi-source fetcher with strict causal publication lags
│   ├── models.py                        # 6 positioning cohorts, Combined score, 5D flow scenarios, 18-sleeve grid
│   ├── backtest.py                      # Conditional forward-risk distribution, PIT tactical backtest, JSON payload
│   ├── dashboard_builder.py             # Self-contained HTML dashboard bundler
│   ├── alerts.py                        # Crowding trigger engine, Jinja2 rendering, deduplication, Gmail/SMTP
│   ├── cli.py                           # `eq-pos` CLI entrypoint
│   └── templates/                       # dashboard.html, email_weekly.html, email_alert.html
└── tests/
    └── test_equity_positioning.py       # Unit, threshold, scenario, email & end-truncation causality tests
```

> **Disclaimer:** Independent quantitative market research built exclusively from public datasets. Informational purposes only — not investment advice.
