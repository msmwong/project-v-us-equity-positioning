"""Quantitative positioning replication models and multi-cohort composite engine.

Produces:
  - 6 disaggregated US equity investor cohort series (raw + PIT / All / 5Y / 2Y Z-scores).
  - Volume-weighted Combined US Equity Positioning Indicator (strictly causal PIT & Restated).
  - 5-day systematic flow forecasts (CTA & Vol-Control) across SPX return scenarios.
  - 18-sleeve US Equity Sector & Factor Crowding Grid.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from equity_positioning.config import (
    AMBER_LONG_THRESHOLD,
    AMBER_SHORT_THRESHOLD,
    COHORT_SPECS,
    CROWDED_LONG_THRESHOLD,
    CROWDED_SHORT_THRESHOLD,
    CTA_US_EQUITY_AUM_BN,
    POSITIONING_START_DATE,
    SECTOR_STYLE_UNIVERSE,
    VOL_CONTROL_US_EQUITY_AUM_BN,
)
from equity_positioning.data_loader import MarketDataset


@dataclass
class PositioningResult:
    """Full output bundle from the US equity positioning engine."""

    daily: pd.DataFrame                       # Daily Combined & Disaggregated Z-scores + SPX (from 2010)
    cohort_views: Dict[str, pd.DataFrame]     # cohort_id -> DataFrame[raw, z_pit, z_all, z_5y, z_2y, pct_pit, pct_all]
    combined_views: pd.DataFrame              # DataFrame[z_pit, z_all, z_5y, z_2y, pct_pit, pct_all, change_1m_pit, change_1m_all, regime_pit, regime_all]
    cta_exposure_pct_aum: pd.Series           # Modeled CTA US equity exposure (% of AUM)
    vol_ctrl_alloc_pct: pd.Series             # Modeled 10% Vol-Control equity allocation (% of AUM)
    risk_parity_alloc_pct: pd.Series          # Modeled Risk-Parity equity allocation (% of AUM)
    systematic_scenarios: List[Dict[str, Any]]  # 5-day CTA & Vol-Control flow projections
    sector_crowding: List[Dict[str, Any]]     # 18 US equity factors & sectors crowding table
    cftc_weekly_flows: List[Dict[str, Any]]   # Weekly CFTC Leveraged Funds flow decomposition (% OI)


def classify_crowding_regime(z: float) -> str:
    """Classify a Z-score into crowding regimes."""
    if pd.isna(z):
        return "NEUTRAL"
    if z >= CROWDED_LONG_THRESHOLD:
        return "CROWDED_LONG"
    if z >= AMBER_LONG_THRESHOLD:
        return "AMBER_LONG"
    if z <= CROWDED_SHORT_THRESHOLD:
        return "CROWDED_SHORT"
    if z <= AMBER_SHORT_THRESHOLD:
        return "AMBER_SHORT"
    return "NEUTRAL"


def regime_display_label(regime: str) -> str:
    return {
        "CROWDED_LONG": "Crowded Long (Trim Risk)",
        "AMBER_LONG": "Stretched Long (Amber)",
        "NEUTRAL": "Neutral",
        "AMBER_SHORT": "Buy Watch (Near −1.5σ)",
        "CROWDED_SHORT": "Contrarian Buy Signal (≤ −1.5σ)",
    }.get(regime, "Neutral")


def _expanding_zscore(s: pd.Series, min_periods: int = 252, clip: float = 4.0) -> pd.Series:
    """Strictly causal expanding-window Z-score (zero look-ahead)."""
    mean = s.expanding(min_periods=min_periods).mean()
    std = s.expanding(min_periods=min_periods).std(ddof=1).replace(0.0, np.nan)
    return ((s - mean) / std).clip(-clip, clip)


def _rolling_zscore(s: pd.Series, window: int, min_periods: int = 252, clip: float = 4.0) -> pd.Series:
    """Strictly causal rolling-window Z-score."""
    mean = s.rolling(window=window, min_periods=min_periods).mean()
    std = s.rolling(window=window, min_periods=min_periods).std(ddof=1).replace(0.0, np.nan)
    return ((s - mean) / std).clip(-clip, clip)


def _full_history_zscore(s: pd.Series, start_date: str = POSITIONING_START_DATE, clip: float = 4.0) -> pd.Series:
    """Restated full-history Z-score anchored on the post-2010 sample ('All' view)."""
    sub = s.loc[s.index >= pd.Timestamp(start_date)].dropna()
    if len(sub) < 30:
        return pd.Series(np.nan, index=s.index)
    mu = float(sub.mean())
    sd = float(sub.std(ddof=1))
    if sd <= 1e-12 or np.isnan(sd):
        return pd.Series(0.0, index=s.index)
    return ((s - mu) / sd).clip(-clip, clip)


def _expanding_percentile(s: pd.Series, min_periods: int = 126) -> pd.Series:
    """Strictly causal expanding percentile rank (0..100) using only history up to bar t."""
    vals = s.to_numpy(dtype=float)
    out = np.full(len(vals), np.nan, dtype=float)
    valid_seen: List[float] = []
    for i, v in enumerate(vals):
        if np.isnan(v):
            continue
        valid_seen.append(v)
        n = len(valid_seen)
        if n >= min_periods:
            arr = np.asarray(valid_seen, dtype=float)
            out[i] = 100.0 * float(np.sum(arr <= v)) / float(n)
    return pd.Series(out, index=s.index)


def _full_history_percentile(s: pd.Series, start_date: str = POSITIONING_START_DATE) -> pd.Series:
    """Full-history percentile rank (0..100) across the post-2010 window."""
    sub = s.loc[s.index >= pd.Timestamp(start_date)]
    pct = sub.rank(pct=True) * 100.0
    return pct.reindex(s.index)


def _blend_causal_components(components: List[Tuple[pd.Series, float]], min_periods: int = 180) -> pd.Series:
    """Standardize each sub-indicator causally and blend with dynamic weight renormalization."""
    idx = components[0][0].index
    num = pd.Series(0.0, index=idx)
    den = pd.Series(0.0, index=idx)
    for series, weight in components:
        z = _expanding_zscore(series, min_periods=min_periods, clip=3.5)
        valid = z.notna()
        num = num + z.fillna(0.0) * weight
        den = den + valid.astype(float) * weight
    return num / den.replace(0.0, np.nan)


def _compute_cta_single_exposure(price: pd.Series, target_vol: float = 0.10) -> pd.Series:
    """Multi-horizon EWMA + Donchian trend exposure (% of AUM) for a single US equity index."""
    ret = np.log(price / price.shift(1))
    ewma_vol = ret.ewm(span=20, min_periods=15).std() * np.sqrt(252.0)
    daily_vol = ret.ewm(span=20, min_periods=15).std().replace(0.0, np.nan)

    # Multi-horizon EWMA trend signals (short, medium, long, secular)
    pairs = [(10, 30, 0.20), (20, 60, 0.30), (50, 120, 0.30), (50, 200, 0.20)]
    trend_sum = pd.Series(0.0, index=price.index)
    for fast, slow, w in pairs:
        ema_f = price.ewm(span=fast, min_periods=fast).mean()
        ema_s = price.ewm(span=slow, min_periods=slow).mean()
        # Volatility-normalized spread
        norm_spread = (ema_f - ema_s) / (price * daily_vol * np.sqrt(slow - fast))
        sig = np.tanh(1.25 * norm_spread)
        trend_sum = trend_sum + w * sig.fillna(0.0)

    # 60-day Donchian channel confirmation
    hi60 = price.rolling(60, min_periods=30).max()
    lo60 = price.rolling(60, min_periods=30).min()
    rng = (hi60 - lo60).replace(0.0, np.nan)
    donchian_sig = (2.0 * (price - lo60) / rng - 1.0).clip(-1.0, 1.0).fillna(0.0)

    blended_signal = 0.80 * trend_sum + 0.20 * donchian_sig
    vol_scalar = (target_vol / ewma_vol.clip(lower=0.06)).clip(0.30, 1.50)
    exposure_pct = (100.0 * blended_signal * vol_scalar).clip(-150.0, 150.0)
    # 2-day execution smoothing
    return exposure_pct.ewm(span=2, min_periods=1).mean()


def compute_cta_cohort(adj_close: pd.DataFrame) -> pd.Series:
    """Modeled CTA US Equity aggregate exposure (% of AUM) across SPY (60%), QQQ (25%), IWM (15%)."""
    weights = [("SPY", 0.60), ("QQQ", 0.25), ("IWM", 0.15)]
    num = pd.Series(0.0, index=adj_close.index)
    den = pd.Series(0.0, index=adj_close.index)
    for sym, w in weights:
        if sym in adj_close.columns:
            exp = _compute_cta_single_exposure(adj_close[sym])
            valid = exp.notna()
            num = num + exp.fillna(0.0) * w
            den = den + valid.astype(float) * w
    return num / den.replace(0.0, np.nan)


def compute_vol_control_and_rp(adj_close: pd.DataFrame) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Compute 10% Vol-Control (50/50 blend of 20d & 63d sleeves), Risk-Parity equity weight (%), and blended raw score."""
    spy_ret = np.log(adj_close["SPY"] / adj_close["SPY"].shift(1))
    vol_20 = (spy_ret.rolling(20, min_periods=15).std(ddof=1) * np.sqrt(252.0)).clip(lower=0.06)
    vol_63 = (spy_ret.rolling(63, min_periods=40).std(ddof=1) * np.sqrt(252.0)).clip(lower=0.06)

    # Industry average of 1M (20d) and 3M (63d) 10% target-volatility sleeves, capped [15%, 150%], smoothed 3 days
    vc_20 = (100.0 * (0.10 / vol_20)).clip(15.0, 150.0)
    vc_63 = (100.0 * (0.10 / vol_63)).clip(15.0, 150.0)
    vc_alloc = (0.50 * vc_20 + 0.50 * vc_63).ewm(span=3, min_periods=1).mean()

    # Risk Parity: inverse-vol equity weight against intermediate & long Treasuries
    ief_ret = np.log(adj_close["IEF"] / adj_close["IEF"].shift(1)) if "IEF" in adj_close.columns else spy_ret * 0.3
    tlt_ret = np.log(adj_close["TLT"] / adj_close["TLT"].shift(1)) if "TLT" in adj_close.columns else spy_ret * 0.6
    eq_v63 = vol_63.clip(lower=0.07)
    ief_v63 = (ief_ret.rolling(63, min_periods=40).std(ddof=1) * np.sqrt(252.0)).clip(lower=0.03)
    tlt_v63 = (tlt_ret.rolling(63, min_periods=40).std(ddof=1) * np.sqrt(252.0)).clip(lower=0.06)

    inv_eq = 1.0 / eq_v63
    inv_bond = 0.5 / ief_v63 + 0.5 / tlt_v63
    rp_share = inv_eq / (inv_eq + inv_bond)
    # Scale by portfolio vol targeting (10% target portfolio vol assuming ~0.0 correlation baseline)
    port_vol = np.sqrt((rp_share * eq_v63) ** 2 + ((1.0 - rp_share) * (0.5 * ief_v63 + 0.5 * tlt_v63)) ** 2).clip(lower=0.04)
    rp_eq_alloc = (100.0 * rp_share * (0.10 / port_vol).clip(0.5, 2.2)).clip(10.0, 120.0).ewm(span=5, min_periods=1).mean()

    blended_raw = 0.65 * vc_alloc + 0.35 * (rp_eq_alloc * 1.5)
    return vc_alloc, rp_eq_alloc, blended_raw


def compute_hf_spec_cohort(ds: MarketDataset) -> pd.Series:
    """Long/Short Hedge Fund equity-book beta & cyclical/credit risk-appetite composite.

    Intentionally excludes CFTC Leveraged Funds index futures net positions because post-2022
    multi-strategy pod-shop index hedging and basis trades invert the futures net signal
    relative to true cash-equity L/S net exposure.
    """
    adj = ds.adj_close
    spy_ret = np.log(adj["SPY"] / adj["SPY"].shift(1))

    # 1. Rolling 63d Hedge Fund Equity Beta (QAI vs SPY)
    if "QAI" in adj.columns:
        qai_ret = np.log(adj["QAI"] / adj["QAI"].shift(1))
        cov = qai_ret.rolling(63, min_periods=40).cov(spy_ret)
        var = spy_ret.rolling(63, min_periods=40).var().replace(0.0, np.nan)
        hf_beta = (cov / var).clip(-0.5, 1.5).ewm(span=5, min_periods=1).mean()
    else:
        hf_beta = pd.Series(np.nan, index=adj.index)

    # 2. High-Beta / Cyclical vs. Defensive Factor Positioning (QQQ/XLP + IWM/USMV 63d momentum)
    factor_parts: List[pd.Series] = []
    if "QQQ" in adj.columns and "XLP" in adj.columns:
        r_cyc = np.log(adj["QQQ"] / adj["XLP"])
        factor_parts.append(r_cyc - r_cyc.shift(63))
    if "IWM" in adj.columns and "USMV" in adj.columns:
        r_beta = np.log(adj["IWM"] / adj["USMV"])
        factor_parts.append(r_beta - r_beta.shift(63))
    elif "IWM" in adj.columns and "XLP" in adj.columns:
        r_beta = np.log(adj["IWM"] / adj["XLP"])
        factor_parts.append(r_beta - r_beta.shift(63))
    cyclical_tilt = sum(factor_parts) / len(factor_parts) if factor_parts else pd.Series(np.nan, index=adj.index)

    # 3. Credit Risk-On Appetite (HYG/IEF 63d log-ratio momentum)
    if "HYG" in adj.columns and "IEF" in adj.columns:
        r_hy = np.log(adj["HYG"] / adj["IEF"])
        credit_risk = r_hy - r_hy.shift(63)
    else:
        credit_risk = pd.Series(np.nan, index=adj.index)

    return _blend_causal_components(
        [
            (hf_beta, 0.40),
            (cyclical_tilt, 0.35),
            (credit_risk, 0.25),
        ],
        min_periods=180,
    )


def compute_options_vol_cohort(ds: MarketDataset) -> pd.Series:
    """Options & Dealer Volatility positioning raw composite."""
    cboe = ds.cboe
    spy = ds.adj_close["SPY"]
    spy_ret = np.log(spy / spy.shift(1))
    rv20 = (spy_ret.rolling(20, min_periods=15).std(ddof=1) * np.sqrt(252.0) * 100.0).clip(lower=4.0)

    vix = cboe["VIX"].clip(lower=8.0)
    vix3m = cboe["VIX3M"].clip(lower=9.0)
    skew = cboe["SKEW"]

    # 1. VIX Term Structure Contango (VIX3M / VIX - 1): high contango -> complacent bullish vol positioning
    term_contango = ((vix3m / vix) - 1.0).ewm(span=5, min_periods=1).mean()

    # 2. Inverted log(VIX): low implied volatility -> bullish complacency / crowded long vol-shorting
    inv_vix = -np.log(vix).ewm(span=5, min_periods=1).mean()

    # 3. Implied-vs-Realized Vol Cushion & Spot vs 20d MA (proxy for positive dealer gamma / calm rally)
    iv_rv_spread = (vix - rv20).ewm(span=5, min_periods=1).mean()
    sma20 = spy.rolling(20, min_periods=15).mean()
    spot_dist = ((spy - sma20) / (spy * (rv20 / 100.0) / np.sqrt(252.0) * np.sqrt(20.0))).clip(-4.0, 4.0)
    gamma_proxy = (0.60 * spot_dist + 0.40 * (iv_rv_spread / 10.0)).ewm(span=5, min_periods=1).mean()

    # 4. CBOE SKEW relative complacency (inverted 63d change: falling tail-hedging fear = higher complacency)
    skew_complacency = -(skew - skew.rolling(126, min_periods=60).mean()).ewm(span=10, min_periods=1).mean()

    return _blend_causal_components(
        [
            (term_contango, 0.35),
            (inv_vix, 0.30),
            (gamma_proxy, 0.25),
            (skew_complacency, 0.10),
        ],
        min_periods=180,
    )


def compute_real_money_cohort(ds: MarketDataset) -> pd.Series:
    """Real Money (Mutual Funds / Asset Managers) & Passive ETF Flows positioning raw composite."""
    adj = ds.adj_close
    dvol = ds.dollar_volume

    # 1. CFTC TFF Asset Managers Net % of OI (causally lagged +3d)
    cftc_am = ds.cftc_daily["us_am_net_pct_oi"]

    # 2. Broad US Equity ETF Signed Dollar-Volume Flow Intensity (SPY + QQQ + IWM)
    flow_parts: List[pd.Series] = []
    for sym in ("SPY", "QQQ", "IWM"):
        if sym in adj.columns and sym in dvol.columns:
            r = adj[sym].pct_change()
            # Smooth directional flow proxy: return-signed dollar volume scaled by total dollar volume
            signed_dv = np.tanh(r / 0.01) * dvol[sym]
            f21 = signed_dv.rolling(21, min_periods=15).sum() / dvol[sym].rolling(21, min_periods=15).sum().replace(0.0, np.nan)
            f63 = signed_dv.rolling(63, min_periods=40).sum() / dvol[sym].rolling(63, min_periods=40).sum().replace(0.0, np.nan)
            flow_parts.append(0.45 * f21 + 0.55 * f63)
    etf_flow_intensity = sum(flow_parts) / len(flow_parts) if flow_parts else pd.Series(np.nan, index=adj.index)

    # 3. Equity vs Treasury Relative Allocation Drift (SPY/IEF 63d & 126d)
    if "IEF" in adj.columns:
        eq_bond = np.log(adj["SPY"] / adj["IEF"])
        alloc_drift = 0.50 * (eq_bond - eq_bond.shift(63)) + 0.50 * (eq_bond - eq_bond.shift(126))
    else:
        alloc_drift = np.log(adj["SPY"] / adj["SPY"].shift(63))

    return _blend_causal_components(
        [
            (cftc_am, 0.45),
            (etf_flow_intensity, 0.35),
            (alloc_drift, 0.20),
        ],
        min_periods=180,
    )


def compute_retail_proxy_cohort(ds: MarketDataset) -> pd.Series:
    """Retail / Individual Investor positioning proxy (Leveraged ETFs + FINRA Margin + CFTC Non-Reportables)."""
    dvol = ds.dollar_volume
    adj = ds.adj_close

    # 1. Leveraged Long vs Inverse ETF Speculation Ratio (2x & 3x US equity ETFs)
    # Combine dollar volume weighted by directional demand across bull vs bear leveraged ETFs
    bull_etfs = [s for s in ("SSO", "QLD", "UPRO", "TQQQ") if s in dvol.columns]
    bear_etfs = [s for s in ("SDS", "QID", "SPXU", "SQQQ") if s in dvol.columns]
    if bull_etfs and bear_etfs:
        bull_dv = dvol[bull_etfs].fillna(0.0).sum(axis=1).rolling(10, min_periods=5).mean()
        bear_dv = dvol[bear_etfs].fillna(0.0).sum(axis=1).rolling(10, min_periods=5).mean()
        # Relative price strength of bull vs bear leveraged ETFs captures asset/AUM expansion too
        bull_ret21 = adj[bull_etfs].pct_change(21).mean(axis=1).fillna(0.0)
        bear_ret21 = adj[bear_etfs].pct_change(21).mean(axis=1).fillna(0.0)
        vol_ratio = np.log((bull_dv + 1e6) / (bear_dv + 1e6))
        lev_spec_index = (0.60 * vol_ratio + 0.40 * (bull_ret21 - bear_ret21) * 5.0).ewm(span=10, min_periods=5).mean()
    else:
        lev_spec_index = pd.Series(np.nan, index=adj.index)

    # 2. FINRA Margin Debt Growth Impulse (strictly lagged +25d)
    if "margin_yoy_pct" in ds.finra_daily.columns and ds.finra_daily["margin_yoy_pct"].notna().any():
        finra_impulse = 0.50 * ds.finra_daily["margin_yoy_pct"] + 0.50 * ds.finra_daily["margin_6m_pct"]
    else:
        finra_impulse = pd.Series(np.nan, index=adj.index)

    # 3. CFTC Non-Reportables (Small / Individual Futures Traders) Net % OI (strictly lagged +3d)
    cftc_small = ds.cftc_daily["us_nonrept_net_pct_oi"]

    return _blend_causal_components(
        [
            (lev_spec_index, 0.45),
            (finra_impulse, 0.35),
            (cftc_small, 0.20),
        ],
        min_periods=180,
    )


def build_standard_views(raw: pd.Series) -> pd.DataFrame:
    """Compute all 4 standardized Z-score views (PIT, All, 5Y, 2Y) and percentiles for a series."""
    df = pd.DataFrame(index=raw.index)
    df["raw"] = raw
    df["z_pit"] = _expanding_zscore(raw, min_periods=252, clip=4.0)
    df["z_2y"] = _rolling_zscore(raw, window=504, min_periods=252, clip=4.0)
    df["z_5y"] = _rolling_zscore(raw, window=1260, min_periods=252, clip=4.0)
    df["z_all"] = _full_history_zscore(raw, start_date=POSITIONING_START_DATE, clip=4.0)
    df["pct_pit"] = _expanding_percentile(raw, min_periods=252)
    df["pct_all"] = _full_history_percentile(raw, start_date=POSITIONING_START_DATE)
    return df


def forecast_systematic_scenarios(
    adj_close: pd.DataFrame,
    cta_current_pct: float,
    vc_current_pct: float,
) -> List[Dict[str, Any]]:
    """Project 5-day CTA and 10% Vol-Control equity flows under 7 SPX return scenarios."""
    scenarios_pct = [-5.0, -2.0, -1.0, 0.0, 1.0, 2.0, 5.0]
    horizon_days = 5
    tail_len = 300  # Sufficient lookback for 200d EWMA and 63d vol

    base_spy = adj_close["SPY"].dropna().iloc[-tail_len:]
    base_qqq = adj_close["QQQ"].dropna().iloc[-tail_len:]
    base_iwm = adj_close["IWM"].dropna().iloc[-tail_len:]
    last_dt = base_spy.index[-1]
    future_dates = pd.bdate_range(last_dt + pd.Timedelta(days=1), periods=horizon_days)

    results: List[Dict[str, Any]] = []
    for spx_move_pct in scenarios_pct:
        # Compound equal daily moves over 5 trading days
        total_spy_mult = 1.0 + spx_move_pct / 100.0
        total_qqq_mult = 1.0 + (spx_move_pct * 1.18) / 100.0
        total_iwm_mult = 1.0 + (spx_move_pct * 1.12) / 100.0

        steps = np.arange(1, horizon_days + 1) / float(horizon_days)
        fut_spy = pd.Series(float(base_spy.iloc[-1]) * (total_spy_mult ** steps), index=future_dates)
        fut_qqq = pd.Series(float(base_qqq.iloc[-1]) * (total_qqq_mult ** steps), index=future_dates)
        fut_iwm = pd.Series(float(base_iwm.iloc[-1]) * (total_iwm_mult ** steps), index=future_dates)

        ext_df = pd.DataFrame(
            {
                "SPY": pd.concat([base_spy, fut_spy]),
                "QQQ": pd.concat([base_qqq, fut_qqq]),
                "IWM": pd.concat([base_iwm, fut_iwm]),
            }
        )

        # CTA projected exposure
        cta_proj_series = compute_cta_cohort(ext_df)
        cta_proj = float(cta_proj_series.iloc[-1])
        cta_delta = cta_proj - cta_current_pct
        cta_flow_bn = (cta_delta / 100.0) * CTA_US_EQUITY_AUM_BN

        # 10% Vol-Control projected allocation (50/50 blend of 20d and 63d sleeves)
        spy_ret = np.log(ext_df["SPY"] / ext_df["SPY"].shift(1))
        v20 = (spy_ret.rolling(20, min_periods=15).std(ddof=1) * np.sqrt(252.0)).clip(lower=0.06)
        v63 = (spy_ret.rolling(63, min_periods=40).std(ddof=1) * np.sqrt(252.0)).clip(lower=0.06)
        vc_20 = (100.0 * (0.10 / v20)).clip(15.0, 150.0)
        vc_63 = (100.0 * (0.10 / v63)).clip(15.0, 150.0)
        vc_series = (0.50 * vc_20 + 0.50 * vc_63).ewm(span=3, min_periods=1).mean()
        vc_proj = float(vc_series.iloc[-1])
        vc_delta = vc_proj - vc_current_pct
        vc_flow_bn = (vc_delta / 100.0) * VOL_CONTROL_US_EQUITY_AUM_BN

        label = "Flat (0%)" if spx_move_pct == 0.0 else f"SPX {spx_move_pct:+.0f}%"
        results.append(
            {
                "scenario": label,
                "spx_move_pct": spx_move_pct,
                "cta_new_pct_aum": round(cta_proj, 1),
                "cta_delta_pct_aum": round(cta_delta, 1),
                "cta_flow_usd_bn": round(cta_flow_bn, 1),
                "vc_new_pct_aum": round(vc_proj, 1),
                "vc_delta_pct_aum": round(vc_delta, 1),
                "vc_flow_usd_bn": round(vc_flow_bn, 1),
                "total_systematic_flow_usd_bn": round(cta_flow_bn + vc_flow_bn, 1),
            }
        )
    return results


def compute_sector_style_crowding(ds: MarketDataset) -> List[Dict[str, Any]]:
    """Compute standardized crowding Z-scores, percentiles, and 63d sparklines for 18 US equity sleeves."""
    adj = ds.adj_close
    dvol = ds.dollar_volume
    spy = adj["SPY"]
    rows: List[Dict[str, Any]] = []

    for meta in SECTOR_STYLE_UNIVERSE:
        sym = meta["ticker"]
        if sym not in adj.columns:
            continue
        px = adj[sym].dropna()
        if len(px) < 260:
            continue

        # 1. Vol-adjusted relative strength vs SPY (63d & 126d)
        rel = np.log(px / spy.reindex(px.index))
        rel_vol = rel.diff().rolling(63, min_periods=40).std(ddof=1).replace(0.0, np.nan)
        rs_63 = (rel - rel.shift(63)) / (rel_vol * np.sqrt(63.0))

        # 2. Standalone CTA-style trend exposure
        trend_sig = _compute_cta_single_exposure(px) / 100.0

        # 3. Signed dollar-volume flow intensity (21d + 63d)
        dv = dvol[sym].reindex(px.index).fillna(0.0)
        r = px.pct_change().fillna(0.0)
        signed_dv = np.tanh(r / 0.012) * dv
        mf_21 = signed_dv.rolling(21, min_periods=15).sum() / dv.rolling(21, min_periods=15).sum().replace(0.0, np.nan)
        mf_63 = signed_dv.rolling(63, min_periods=40).sum() / dv.rolling(63, min_periods=40).sum().replace(0.0, np.nan)
        mf = 0.45 * mf_21 + 0.55 * mf_63

        raw = _blend_causal_components([(rs_63, 0.40), (trend_sig, 0.35), (mf, 0.25)], min_periods=126)
        z_all = _full_history_zscore(raw, start_date=POSITIONING_START_DATE, clip=3.5)
        z_pit = _expanding_zscore(raw, min_periods=180, clip=3.5)
        pct_all = _full_history_percentile(raw, start_date=POSITIONING_START_DATE)

        z_now = float(z_all.iloc[-1]) if pd.notna(z_all.iloc[-1]) else 0.0
        z_pit_now = float(z_pit.iloc[-1]) if pd.notna(z_pit.iloc[-1]) else 0.0
        z_1m_ago = float(z_all.iloc[-21]) if len(z_all) > 21 and pd.notna(z_all.iloc[-21]) else z_now
        pct_now = float(pct_all.iloc[-1]) if pd.notna(pct_all.iloc[-1]) else 50.0
        regime = classify_crowding_regime(z_now)

        spark = [round(float(v), 2) for v in z_all.iloc[-63:].fillna(0.0).tolist()]
        ret_1m = float((px.iloc[-1] / px.iloc[-22] - 1.0) * 100.0) if len(px) > 22 else 0.0

        rows.append(
            {
                "ticker": sym,
                "name": meta["name"],
                "group": meta["group"],
                "z_score": round(z_now, 2),
                "z_pit": round(z_pit_now, 2),
                "change_1m": round(z_now - z_1m_ago, 2),
                "percentile": int(round(pct_now)),
                "regime": regime,
                "status_label": regime_display_label(regime),
                "ret_1m_pct": round(ret_1m, 2),
                "sparkline": spark,
            }
        )

    rows.sort(key=lambda r: r["z_score"], reverse=True)
    return rows


def extract_cftc_weekly_flows(ds: MarketDataset, weeks: int = 52) -> List[Dict[str, Any]]:
    """Extract latest N weeks of CFTC Leveraged Funds US equity flow decomposition (% of OI)."""
    df = ds.cftc_weekly_raw.tail(weeks)
    out: List[Dict[str, Any]] = []
    for dt, row in df.iterrows():
        out.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "lev_net_pct_oi": round(float(row.get("us_lev_net_pct_oi", 0.0)), 2) if pd.notna(row.get("us_lev_net_pct_oi")) else None,
                "am_net_pct_oi": round(float(row.get("us_am_net_pct_oi", 0.0)), 2) if pd.notna(row.get("us_am_net_pct_oi")) else None,
                "new_long": round(float(row.get("us_lev_new_long_pct_oi", 0.0)), 2),
                "closed_short": round(float(row.get("us_lev_closed_short_pct_oi", 0.0)), 2),
                "closed_long": round(float(row.get("us_lev_closed_long_pct_oi", 0.0)), 2),
                "new_short": round(float(row.get("us_lev_new_short_pct_oi", 0.0)), 2),
                "net_flow": round(float(row.get("us_lev_net_flow_pct_oi", 0.0)), 2),
            }
        )
    return out


def compute_us_equity_positioning(ds: MarketDataset) -> PositioningResult:
    """Run all 6 disaggregated investor cohorts and construct the Combined US Equity Positioning Indicator."""
    cta_exp = compute_cta_cohort(ds.adj_close)
    vc_alloc, rp_alloc, vc_rp_raw = compute_vol_control_and_rp(ds.adj_close)
    hf_raw = compute_hf_spec_cohort(ds)
    opt_raw = compute_options_vol_cohort(ds)
    rm_raw = compute_real_money_cohort(ds)
    retail_raw = compute_retail_proxy_cohort(ds)

    raw_by_cohort: Dict[str, pd.Series] = {
        "CTA_TREND": cta_exp,
        "VOL_CONTROL": vc_rp_raw,
        "HF_SPEC": hf_raw,
        "OPTIONS_VOL": opt_raw,
        "REAL_MONEY": rm_raw,
        "RETAIL_PROXY": retail_raw,
    }

    cohort_views: Dict[str, pd.DataFrame] = {
        cid: build_standard_views(series) for cid, series in raw_by_cohort.items()
    }

    # Construct Combined Positioning Score as volume-weighted average of capped cohort Z-scores,
    # then re-standardize so the combined score has exact unit variance (σ = 1.0)
    idx = ds.calendar
    weighted_pit = pd.Series(0.0, index=idx)
    weight_sum_pit = pd.Series(0.0, index=idx)
    weighted_all = pd.Series(0.0, index=idx)
    weight_sum_all = pd.Series(0.0, index=idx)

    for spec in COHORT_SPECS:
        df_c = cohort_views[spec.id]
        # Cap individual cohorts at ±3.0σ to prevent single-group concentration
        z_p = df_c["z_pit"].clip(-3.0, 3.0)
        z_a = df_c["z_all"].clip(-3.0, 3.0)
        weighted_pit = weighted_pit + z_p.fillna(0.0) * spec.weight
        weight_sum_pit = weight_sum_pit + z_p.notna().astype(float) * spec.weight
        weighted_all = weighted_all + z_a.fillna(0.0) * spec.weight
        weight_sum_all = weight_sum_all + z_a.notna().astype(float) * spec.weight

    raw_combined_pit = weighted_pit / weight_sum_pit.replace(0.0, np.nan)
    raw_combined_all = weighted_all / weight_sum_all.replace(0.0, np.nan)

    combined = pd.DataFrame(index=idx)
    combined["raw_weighted_pit"] = raw_combined_pit
    combined["z_pit"] = _expanding_zscore(raw_combined_pit, min_periods=252, clip=3.5)
    combined["z_2y"] = _rolling_zscore(raw_combined_pit, window=504, min_periods=252, clip=3.5)
    combined["z_5y"] = _rolling_zscore(raw_combined_pit, window=1260, min_periods=252, clip=3.5)
    combined["z_all"] = _full_history_zscore(raw_combined_all, start_date=POSITIONING_START_DATE, clip=3.5)
    combined["pct_pit"] = _expanding_percentile(raw_combined_pit, min_periods=252)
    combined["pct_all"] = _full_history_percentile(raw_combined_all, start_date=POSITIONING_START_DATE)
    combined["change_1m_pit"] = combined["z_pit"] - combined["z_pit"].shift(20)
    combined["change_1m_all"] = combined["z_all"] - combined["z_all"].shift(20)
    combined["regime_pit"] = combined["z_pit"].apply(classify_crowding_regime)
    combined["regime_all"] = combined["z_all"].apply(classify_crowding_regime)

    # Trim output frame cleanly to the Jan 2010 positioning start date
    start_ts = pd.Timestamp(POSITIONING_START_DATE)
    combined_trim = combined.loc[combined.index >= start_ts].copy()
    cohort_views_trim = {cid: df.loc[df.index >= start_ts].copy() for cid, df in cohort_views.items()}

    # Flat daily summary DataFrame for CSV export and backtesting
    daily = pd.DataFrame(index=combined_trim.index)
    daily["spx_close"] = ds.close["^GSPC"].reindex(daily.index) if "^GSPC" in ds.close.columns else ds.close["SPY"].reindex(daily.index)
    daily["ndx_close"] = ds.close["^NDX"].reindex(daily.index) if "^NDX" in ds.close.columns else np.nan
    daily["spy_adj_close"] = ds.adj_close["SPY"].reindex(daily.index)
    daily["vix"] = ds.cboe["VIX"].reindex(daily.index)
    daily["combined_z_pit"] = combined_trim["z_pit"]
    daily["combined_z_all"] = combined_trim["z_all"]
    daily["combined_z_5y"] = combined_trim["z_5y"]
    daily["combined_z_2y"] = combined_trim["z_2y"]
    daily["combined_pct_pit"] = combined_trim["pct_pit"]
    daily["combined_pct_all"] = combined_trim["pct_all"]
    daily["combined_change_1m_pit"] = combined_trim["change_1m_pit"]
    daily["combined_change_1m_all"] = combined_trim["change_1m_all"]
    daily["regime_pit"] = combined_trim["regime_pit"]
    daily["regime_all"] = combined_trim["regime_all"]
    daily["cta_exposure_pct_aum"] = cta_exp.reindex(daily.index)
    daily["vol_ctrl_alloc_pct"] = vc_alloc.reindex(daily.index)
    daily["risk_parity_alloc_pct"] = rp_alloc.reindex(daily.index)

    for spec in COHORT_SPECS:
        cid = spec.id.lower()
        daily[f"{cid}_z_pit"] = cohort_views_trim[spec.id]["z_pit"]
        daily[f"{cid}_z_all"] = cohort_views_trim[spec.id]["z_all"]
        daily[f"{cid}_pct_all"] = cohort_views_trim[spec.id]["pct_all"]

    cta_now = float(cta_exp.dropna().iloc[-1])
    vc_now = float(vc_alloc.dropna().iloc[-1])
    scenarios = forecast_systematic_scenarios(ds.adj_close, cta_current_pct=cta_now, vc_current_pct=vc_now)
    sector_crowding = compute_sector_style_crowding(ds)
    cftc_flows = extract_cftc_weekly_flows(ds, weeks=52)

    return PositioningResult(
        daily=daily,
        cohort_views=cohort_views_trim,
        combined_views=combined_trim,
        cta_exposure_pct_aum=cta_exp.loc[cta_exp.index >= start_ts],
        vol_ctrl_alloc_pct=vc_alloc.loc[vc_alloc.index >= start_ts],
        risk_parity_alloc_pct=rp_alloc.loc[rp_alloc.index >= start_ts],
        systematic_scenarios=scenarios,
        sector_crowding=sector_crowding,
        cftc_weekly_flows=cftc_flows,
    )
