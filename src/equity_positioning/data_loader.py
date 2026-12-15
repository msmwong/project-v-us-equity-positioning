"""Multi-source public data ingestion and local caching for US Equity Positioning Tracker.

Sources (100% free public endpoints, zero API keys required):
  1. Yahoo Finance daily OHLCV + adjusted close for US indices, ETFs, sectors, and factors.
  2. CFTC Traders in Financial Futures (TFF) Socrata API: weekly Leveraged Funds, Asset Managers,
     Dealers, and Non-Reportables positioning on E-mini S&P 500, Nasdaq-100, and Russell 2000.
  3. CBOE official daily CSVs: VIX, VIX3M, SKEW historical series.
  4. FINRA official monthly Excel: Customers' Securities Margin Debt & Free Credit Balances.

All lower-frequency series (CFTC weekly, FINRA monthly) are shifted forward by their strict
real-world publication lag before alignment to the SPY trading calendar to guarantee zero
look-ahead bias.
"""

from __future__ import annotations

import io
import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import requests

from equity_positioning.config import (
    ALL_YAHOO_TICKERS,
    CBOE_URLS,
    CFTC_CONTRACTS,
    CFTC_PUBLICATION_LAG_DAYS,
    CFTC_TFF_ENDPOINT,
    DATA_FETCH_START,
    FINRA_MARGIN_URL,
    FINRA_PUBLICATION_LAG_DAYS,
    RAW_DIR,
)

LOGGER = logging.getLogger(__name__)
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"


@dataclass
class MarketDataset:
    """Aligned daily multi-source dataset anchored on the SPY US equity trading calendar."""

    calendar: pd.DatetimeIndex
    adj_close: pd.DataFrame          # ticker -> adjusted close (aligned to calendar)
    close: pd.DataFrame              # ticker -> raw close
    volume: pd.DataFrame             # ticker -> daily share volume
    dollar_volume: pd.DataFrame      # ticker -> close * volume (USD)
    cboe: pd.DataFrame               # columns: VIX, VIX3M, SKEW (daily aligned)
    cftc_daily: pd.DataFrame         # causally lagged (+3d) CFTC TFF positioning aligned daily
    cftc_weekly_raw: pd.DataFrame    # weekly CFTC TFF flows/positions by contract (for flow charts)
    finra_daily: pd.DataFrame        # causally lagged (+25d) FINRA margin statistics aligned daily
    source_meta: Dict[str, Any]      # audit metadata (dates, row counts, status)


def _safe_filename(symbol: str) -> str:
    return symbol.replace("^", "_").replace("=", "_").replace("/", "_")


def _http_get(
    session: requests.Session,
    url: str,
    params: Optional[Dict[str, Any]] = None,
    timeout: int = 25,
    retries: int = 3,
) -> requests.Response:
    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            resp = session.get(url, params=params, timeout=timeout)
            resp.raise_for_status()
            return resp
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(0.8 * attempt)
    raise RuntimeError(f"HTTP GET failed after {retries} attempts for {url}: {last_err}")


def fetch_yahoo_ticker(
    symbol: str,
    session: requests.Session,
    cache_dir: Path,
    refresh: bool = False,
    start_date: str = DATA_FETCH_START,
) -> pd.DataFrame:
    """Download or load cached daily OHLCV + adjusted close via yfinance with local CSV caching."""
    del session  # yfinance manages its own curl_cffi TLS session cleanly
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{_safe_filename(symbol)}.csv"

    if cache_path.exists() and not refresh:
        df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        df.index = pd.to_datetime(df.index).normalize()
        return df.sort_index()

    import yfinance as yf

    last_err: Optional[Exception] = None
    hist: Optional[pd.DataFrame] = None
    for attempt in range(1, 4):
        try:
            ticker = yf.Ticker(symbol)
            hist = ticker.history(start=start_date, interval="1d", auto_adjust=False, actions=False)
            if hist is not None and not hist.empty:
                break
        except Exception as exc:
            last_err = exc
            time.sleep(0.8 * attempt)

    if hist is None or hist.empty:
        raise RuntimeError(f"yfinance returned empty history for {symbol}: {last_err}")

    idx = pd.to_datetime(hist.index)
    if idx.tz is not None:
        idx = idx.tz_convert("America/New_York").tz_localize(None)
    idx = idx.normalize()

    close_col = hist["Close"]
    adj_col = hist["Adj Close"] if "Adj Close" in hist.columns else close_col
    df = pd.DataFrame(
        {
            "open": pd.to_numeric(hist["Open"].values, errors="coerce"),
            "high": pd.to_numeric(hist["High"].values, errors="coerce"),
            "low": pd.to_numeric(hist["Low"].values, errors="coerce"),
            "close": pd.to_numeric(close_col.values, errors="coerce"),
            "volume": pd.to_numeric(hist["Volume"].values, errors="coerce"),
            "adj_close": pd.to_numeric(adj_col.values, errors="coerce"),
        },
        index=idx,
    )
    df = df[~df.index.duplicated(keep="last")].sort_index()

    # Recover latest session close when Yahoo temporarily returns NaN Close/Adj Close
    # on US ETFs during overnight settlement (~20:00-23:00 ET / 09:00-12:00 HKT).
    meta = getattr(ticker, "history_metadata", None) or {}
    rmp = meta.get("regularMarketPrice")
    rmt = meta.get("regularMarketTime")
    rmt_date: Optional[pd.Timestamp] = None
    if rmp is not None and rmt is not None:
        try:
            rmp_val = float(rmp)
            if np.isfinite(rmp_val) and rmp_val > 0.0:
                ts_rmt = pd.to_datetime(rmt, unit="s", utc=True) if isinstance(rmt, (int, float)) else pd.to_datetime(rmt)
                if ts_rmt.tzinfo is None:
                    ts_rmt = ts_rmt.tz_localize("UTC")
                rmt_date = ts_rmt.tz_convert("America/New_York").tz_localize(None).normalize()
                if rmt_date in df.index:
                    if pd.isna(df.loc[rmt_date, "close"]):
                        df.loc[rmt_date, "close"] = rmp_val
                    if pd.isna(df.loc[rmt_date, "adj_close"]):
                        df.loc[rmt_date, "adj_close"] = rmp_val
                elif not df.empty and rmt_date > df.index.max():
                    df.loc[rmt_date] = {
                        "open": float(meta.get("chartPreviousClose") or rmp_val),
                        "high": float(meta.get("regularMarketDayHigh") or rmp_val),
                        "low": float(meta.get("regularMarketDayLow") or rmp_val),
                        "close": rmp_val,
                        "volume": float(meta.get("regularMarketVolume") or 0.0),
                        "adj_close": rmp_val,
                    }
        except Exception:
            pass

    # Secondary fallback: if the final bar still has NaN close, pull latest regular-session 1h bar
    if not df.empty and pd.isna(df["close"].iloc[-1]):
        missing_dt = df.index[-1]
        try:
            h1h = ticker.history(period="5d", interval="1h", auto_adjust=False, actions=False)
            if h1h is not None and not h1h.empty:
                h1h_idx = pd.to_datetime(h1h.index)
                if h1h_idx.tz is not None:
                    h1h_idx = h1h_idx.tz_convert("America/New_York").tz_localize(None)
                same_day = pd.to_numeric(h1h.loc[h1h_idx.normalize() == missing_dt, "Close"], errors="coerce").dropna()
                if not same_day.empty:
                    last_px = float(same_day.iloc[-1])
                    df.loc[missing_dt, "close"] = last_px
                    if pd.isna(df.loc[missing_dt, "adj_close"]):
                        df.loc[missing_dt, "adj_close"] = last_px
        except Exception:
            pass

    df = df.dropna(subset=["close"]).copy()
    df["adj_close"] = df["adj_close"].fillna(df["close"])
    df["volume"] = df["volume"].fillna(0.0)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.to_csv(cache_path, index_label="date")
    return df


def fetch_cboe_series(
    session: requests.Session,
    cache_dir: Path,
    refresh: bool = False,
) -> pd.DataFrame:
    """Download or load cached CBOE official daily VIX, VIX3M, and SKEW CSVs."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    frames: Dict[str, pd.Series] = {}

    for key, url in CBOE_URLS.items():
        cache_path = cache_dir / f"{key}_History.csv"
        try:
            if cache_path.exists() and not refresh:
                csv_text = cache_path.read_text(encoding="utf-8")
            else:
                resp = _http_get(session, url, timeout=20)
                csv_text = resp.text
                cache_path.write_text(csv_text, encoding="utf-8")

            df = pd.read_csv(io.StringIO(csv_text))
            df.columns = [str(c).strip().upper() for c in df.columns]
            date_col = "DATE" if "DATE" in df.columns else df.columns[0]
            val_col = "CLOSE" if "CLOSE" in df.columns else (key if key in df.columns else df.columns[-1])
            s = pd.Series(
                pd.to_numeric(df[val_col], errors="coerce").values,
                index=pd.to_datetime(df[date_col], errors="coerce"),
                name=key,
            ).dropna()
            s = s[~s.index.duplicated(keep="last")].sort_index()
            frames[key] = s
        except Exception as exc:
            LOGGER.warning("CBOE feed %s failed (%s); will fall back to Yahoo proxy if available.", key, exc)

    if not frames:
        return pd.DataFrame(columns=list(CBOE_URLS.keys()))
    return pd.DataFrame(frames).sort_index()


def fetch_cftc_tff(
    session: requests.Session,
    cache_dir: Path,
    refresh: bool = False,
) -> pd.DataFrame:
    """Download or load cached CFTC TFF weekly futures positioning for ES, NQ, and RTY."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    contract_frames: List[pd.DataFrame] = []

    select_cols = ",".join(
        [
            "report_date_as_yyyy_mm_dd",
            "cftc_contract_market_code",
            "open_interest_all",
            "lev_money_positions_long",
            "lev_money_positions_short",
            "asset_mgr_positions_long",
            "asset_mgr_positions_short",
            "dealer_positions_long_all",
            "dealer_positions_short_all",
            "nonrept_positions_long_all",
            "nonrept_positions_short_all",
            "change_in_lev_money_long",
            "change_in_lev_money_short",
            "change_in_asset_mgr_long",
            "change_in_asset_mgr_short",
        ]
    )

    for key, spec in CFTC_CONTRACTS.items():
        code = str(spec["code"])
        cache_path = cache_dir / f"tff_{key}_{code}.json"
        if cache_path.exists() and not refresh:
            rows = json.loads(cache_path.read_text(encoding="utf-8"))
        else:
            params = {
                "$select": select_cols,
                "$where": f"cftc_contract_market_code='{code}'",
                "$order": "report_date_as_yyyy_mm_dd ASC",
                "$limit": 5000,
            }
            resp = _http_get(session, CFTC_TFF_ENDPOINT, params=params, timeout=25)
            rows = resp.json()
            cache_path.write_text(json.dumps(rows), encoding="utf-8")

        if not rows:
            LOGGER.warning("No CFTC TFF rows returned for %s (%s)", key, code)
            continue

        df = pd.DataFrame(rows)
        df["report_date"] = pd.to_datetime(df["report_date_as_yyyy_mm_dd"]).dt.normalize()
        num_cols = [c for c in df.columns if c not in ("report_date_as_yyyy_mm_dd", "cftc_contract_market_code", "report_date")]
        for col in num_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Group by report_date in case contract name split ever created duplicate dates
        df = df.groupby("report_date", as_index=True)[num_cols].last().sort_index()
        oi = df["open_interest_all"].replace(0, np.nan)

        out = pd.DataFrame(index=df.index)
        out[f"{key}_oi"] = oi
        out[f"{key}_lev_net_pct_oi"] = 100.0 * (df["lev_money_positions_long"] - df["lev_money_positions_short"]) / oi
        out[f"{key}_am_net_pct_oi"] = 100.0 * (df["asset_mgr_positions_long"] - df["asset_mgr_positions_short"]) / oi
        out[f"{key}_dealer_net_pct_oi"] = 100.0 * (df["dealer_positions_long_all"] - df["dealer_positions_short_all"]) / oi
        out[f"{key}_nonrept_net_pct_oi"] = 100.0 * (df["nonrept_positions_long_all"] - df["nonrept_positions_short_all"]) / oi

        # Weekly flow decomposition (% of OI) for Leveraged Funds: New Long, Closed Short, Closed Long, New Short
        d_long = df["change_in_lev_money_long"].fillna(0.0)
        d_short = df["change_in_lev_money_short"].fillna(0.0)
        out[f"{key}_lev_new_long_pct_oi"] = 100.0 * d_long.clip(lower=0.0) / oi
        out[f"{key}_lev_closed_long_pct_oi"] = 100.0 * d_long.clip(upper=0.0) / oi  # negative
        out[f"{key}_lev_closed_short_pct_oi"] = 100.0 * (-d_short.clip(upper=0.0)) / oi  # positive buying
        out[f"{key}_lev_new_short_pct_oi"] = 100.0 * (-d_short.clip(lower=0.0)) / oi  # negative selling
        out[f"{key}_lev_net_flow_pct_oi"] = 100.0 * (d_long - d_short) / oi

        contract_frames.append(out)

    if not contract_frames:
        raise RuntimeError("Failed to load any CFTC TFF contracts.")

    merged = pd.concat(contract_frames, axis=1).sort_index()

    # Weighted US Equity composite across ES (60%), NQ (25%), RTY (15%) with dynamic weight renormalization if RTY missing
    def _weighted_combo(suffix: str) -> pd.Series:
        num = pd.Series(0.0, index=merged.index)
        den = pd.Series(0.0, index=merged.index)
        for key, spec in CFTC_CONTRACTS.items():
            col = f"{key}_{suffix}"
            if col in merged.columns:
                w = float(spec["weight"])
                valid = merged[col].notna()
                num = num + merged[col].fillna(0.0) * w
                den = den + valid.astype(float) * w
        return num / den.replace(0.0, np.nan)

    merged["us_lev_net_pct_oi"] = _weighted_combo("lev_net_pct_oi")
    merged["us_am_net_pct_oi"] = _weighted_combo("am_net_pct_oi")
    merged["us_dealer_net_pct_oi"] = _weighted_combo("dealer_net_pct_oi")
    merged["us_nonrept_net_pct_oi"] = _weighted_combo("nonrept_net_pct_oi")
    merged["us_lev_new_long_pct_oi"] = _weighted_combo("lev_new_long_pct_oi")
    merged["us_lev_closed_short_pct_oi"] = _weighted_combo("lev_closed_short_pct_oi")
    merged["us_lev_closed_long_pct_oi"] = _weighted_combo("lev_closed_long_pct_oi")
    merged["us_lev_new_short_pct_oi"] = _weighted_combo("lev_new_short_pct_oi")
    merged["us_lev_net_flow_pct_oi"] = _weighted_combo("lev_net_flow_pct_oi")

    return merged


def fetch_finra_margin(
    session: requests.Session,
    cache_dir: Path,
    refresh: bool = False,
) -> pd.DataFrame:
    """Download or load cached FINRA monthly margin debt & credit balances Excel."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "margin-statistics.xlsx"

    try:
        if cache_path.exists() and not refresh:
            raw_bytes = cache_path.read_bytes()
        else:
            finra_session = requests.Session()
            finra_session.headers.update({"User-Agent": "Mozilla/5.0"})
            resp = _http_get(finra_session, FINRA_MARGIN_URL, timeout=25)
            raw_bytes = resp.content
            cache_path.write_bytes(raw_bytes)

        df = pd.read_excel(io.BytesIO(raw_bytes))
        ym_col = df.columns[0]
        debit_col = [c for c in df.columns if "Debit" in str(c)][0]
        cash_cols = [c for c in df.columns if "Free Credit" in str(c)]

        # Parse YYYY-MM to month-end Timestamp
        parsed_dt = pd.to_datetime(df[ym_col].astype(str).str.strip(), format="%Y-%m", errors="coerce")
        valid = parsed_dt.notna()
        df = df.loc[valid].copy()
        month_end = parsed_dt.loc[valid] + pd.offsets.MonthEnd(0)

        out = pd.DataFrame(index=month_end)
        out["margin_debit"] = pd.to_numeric(df[debit_col].values, errors="coerce")
        if cash_cols:
            credit_sum = sum(pd.to_numeric(df[c].values, errors="coerce") for c in cash_cols)
            out["free_credit"] = credit_sum
            out["net_margin_balance"] = out["margin_debit"] - out["free_credit"]
        else:
            out["free_credit"] = np.nan
            out["net_margin_balance"] = out["margin_debit"]

        out = out.dropna(subset=["margin_debit"])
        out = out[~out.index.duplicated(keep="last")].sort_index()
        out["margin_yoy_pct"] = out["margin_debit"].pct_change(12) * 100.0
        out["margin_6m_pct"] = out["margin_debit"].pct_change(6) * 100.0
        return out
    except Exception as exc:
        LOGGER.warning("FINRA margin feed failed (%s); Retail cohort will run without FINRA input.", exc)
        return pd.DataFrame(columns=["margin_debit", "free_credit", "net_margin_balance", "margin_yoy_pct", "margin_6m_pct"])


def load_all_market_data(
    refresh: bool = False,
    raw_dir: Path = RAW_DIR,
) -> MarketDataset:
    """Fetch/load all public feeds and strictly causally align them onto the SPY daily calendar."""
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    yahoo_dir = raw_dir / "yahoo"
    cboe_dir = raw_dir / "cboe"
    cftc_dir = raw_dir / "cftc"
    finra_dir = raw_dir / "finra"

    # 1. Yahoo Finance daily equity/ETF/sector universe
    yahoo_frames: Dict[str, pd.DataFrame] = {}
    failed_tickers: List[str] = []
    for sym in ALL_YAHOO_TICKERS:
        try:
            yahoo_frames[sym] = fetch_yahoo_ticker(sym, session=session, cache_dir=yahoo_dir, refresh=refresh)
        except Exception as exc:
            LOGGER.warning("Failed to fetch Yahoo ticker %s: %s", sym, exc)
            failed_tickers.append(sym)

    if "SPY" not in yahoo_frames:
        raise RuntimeError("Critical anchor ticker SPY failed to load from Yahoo Finance.")

    calendar = yahoo_frames["SPY"].index.sort_values()

    adj_close = pd.DataFrame(index=calendar)
    close = pd.DataFrame(index=calendar)
    volume = pd.DataFrame(index=calendar)
    dollar_volume = pd.DataFrame(index=calendar)

    for sym, df in yahoo_frames.items():
        # Strictly forward-fill only after a ticker's inception date (never backfill before inception!)
        re = df.reindex(calendar)
        first_valid = df.index.min()
        mask_after_start = calendar >= first_valid
        adj_s = re["adj_close"].where(~mask_after_start, re["adj_close"].ffill())
        cls_s = re["close"].where(~mask_after_start, re["close"].ffill())
        vol_s = re["volume"].where(~mask_after_start, re["volume"].fillna(0.0))

        adj_close[sym] = adj_s
        close[sym] = cls_s
        volume[sym] = vol_s
        dollar_volume[sym] = cls_s * vol_s

    # 2. CBOE Volatility & Skew (with Yahoo fallback for any missing tail dates)
    cboe_raw = fetch_cboe_series(session=session, cache_dir=cboe_dir, refresh=refresh)
    cboe_aligned = pd.DataFrame(index=calendar)
    for col, y_sym in [("VIX", "^VIX"), ("VIX3M", "^VIX3M"), ("SKEW", "^SKEW")]:
        s = cboe_raw[col].reindex(calendar) if col in cboe_raw.columns else pd.Series(np.nan, index=calendar)
        if y_sym in close.columns:
            s = s.combine_first(close[y_sym])
        cboe_aligned[col] = s.ffill()

    # 3. CFTC TFF Weekly -> strictly lagged by +3 calendar days (Tuesday -> Friday publication)
    cftc_weekly = fetch_cftc_tff(session=session, cache_dir=cftc_dir, refresh=refresh)
    cftc_lagged = cftc_weekly.copy()
    cftc_lagged.index = cftc_lagged.index + pd.Timedelta(days=CFTC_PUBLICATION_LAG_DAYS)
    cftc_daily = cftc_lagged.reindex(calendar.union(cftc_lagged.index)).sort_index().ffill().reindex(calendar)

    # 4. FINRA Monthly Margin Debt -> strictly lagged by +25 calendar days
    finra_monthly = fetch_finra_margin(session=session, cache_dir=finra_dir, refresh=refresh)
    if not finra_monthly.empty:
        finra_lagged = finra_monthly.copy()
        finra_lagged.index = finra_lagged.index + pd.Timedelta(days=FINRA_PUBLICATION_LAG_DAYS)
        finra_daily = finra_lagged.reindex(calendar.union(finra_lagged.index)).sort_index().ffill().reindex(calendar)
    else:
        finra_daily = pd.DataFrame(index=calendar, columns=["margin_debit", "free_credit", "net_margin_balance", "margin_yoy_pct", "margin_6m_pct"])

    source_meta = {
        "as_of_date": calendar[-1].strftime("%Y-%m-%d"),
        "calendar_start": calendar[0].strftime("%Y-%m-%d"),
        "calendar_days": int(len(calendar)),
        "yahoo_loaded": len(yahoo_frames),
        "yahoo_failed": failed_tickers,
        "cftc_last_report_date": cftc_weekly.index[-1].strftime("%Y-%m-%d") if not cftc_weekly.empty else None,
        "cftc_weeks": int(len(cftc_weekly)),
        "cftc_lag_days": CFTC_PUBLICATION_LAG_DAYS,
        "cboe_last_date": cboe_raw.index[-1].strftime("%Y-%m-%d") if not cboe_raw.empty else None,
        "finra_last_month": finra_monthly.index[-1].strftime("%Y-%m-%d") if not finra_monthly.empty else None,
        "finra_lag_days": FINRA_PUBLICATION_LAG_DAYS,
    }

    return MarketDataset(
        calendar=calendar,
        adj_close=adj_close,
        close=close,
        volume=volume,
        dollar_volume=dollar_volume,
        cboe=cboe_aligned,
        cftc_daily=cftc_daily,
        cftc_weekly_raw=cftc_weekly,
        finra_daily=finra_daily,
        source_meta=source_meta,
    )
