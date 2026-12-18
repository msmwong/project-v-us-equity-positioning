"""Conditional forward-return left-tail risk analytics, strictly causal PIT tactical backtester,
and dashboard payload serializer for US Equity Positioning Tracker."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from equity_positioning.config import (
    AMBER_LONG_THRESHOLD,
    BACKTEST_WARMUP_DAYS,
    COHORT_SPECS,
    CROWDED_LONG_THRESHOLD,
    CROWDED_SHORT_THRESHOLD,
    DASHBOARD_PAYLOAD_PATH,
    DEFAULT_TIMEZONE,
    IS_OOS_SPLIT_RATIO,
    POSITIONING_CSV_PATH,
    TX_COST_BPS,
    TX_COST_RATE,
)
from equity_positioning.data_loader import MarketDataset
from equity_positioning.models import PositioningResult, regime_display_label


@dataclass
class BacktestResult:
    """Output bundle from forward-return left-tail analysis and tactical PIT backtest."""

    forward_risk_buckets: List[Dict[str, Any]]
    strategy_frame: pd.DataFrame
    metrics_full: Dict[str, Any]
    metrics_is: Dict[str, Any]
    metrics_oos: Dict[str, Any]
    split_date: str
    rebalance_ledger: List[Dict[str, Any]]


def compute_forward_return_risk(daily: pd.DataFrame) -> List[Dict[str, Any]]:
    """Compute conditional 1M (21d) & 3M (63d) SPX forward returns and left-tail risk by causal PIT Z-score bucket."""
    df = daily[["spx_close", "spy_adj_close", "combined_z_pit"]].dropna().copy()
    if len(df) < 120:
        return []

    px = df["spy_adj_close"]
    df["fwd_21d_pct"] = (px.shift(-21) / px - 1.0) * 100.0
    df["fwd_63d_pct"] = (px.shift(-63) / px - 1.0) * 100.0

    # Forward 63-day max trough drop from entry price (measures pullback risk over the 0-3M tactical horizon)
    px_arr = px.to_numpy(dtype=float)
    fwd_dd = np.full(len(px_arr), np.nan, dtype=float)
    for i in range(len(px_arr) - 63):
        window_min = float(np.min(px_arr[i + 1 : i + 64]))
        fwd_dd[i] = (window_min / px_arr[i] - 1.0) * 100.0
    df["fwd_63d_trough_pct"] = fwd_dd

    buckets: List[Tuple[str, str, pd.Series]] = [
        ("CROWDED_SHORT", "≤ -1.50σ (Contrarian Buy)", df["combined_z_pit"] <= -1.50),
        ("UNDERWEIGHT", "-1.50σ to -0.50σ (Light)", (df["combined_z_pit"] > -1.50) & (df["combined_z_pit"] <= -0.50)),
        ("NEUTRAL", "-0.50σ to +0.50σ (Neutral)", (df["combined_z_pit"] > -0.50) & (df["combined_z_pit"] <= 0.50)),
        ("CONSTRUCTIVE", "+0.50σ to +1.25σ (Long)", (df["combined_z_pit"] > 0.50) & (df["combined_z_pit"] < 1.25)),
        ("AMBER_LONG", "+1.25σ to +1.50σ (Amber)", (df["combined_z_pit"] >= 1.25) & (df["combined_z_pit"] < 1.50)),
        ("CROWDED_LONG", "≥ +1.50σ (Crowded Long)", df["combined_z_pit"] >= 1.50),
    ]

    results: List[Dict[str, Any]] = []
    for key, label, mask in buckets:
        sub21 = df.loc[mask, "fwd_21d_pct"].dropna()
        sub63 = df.loc[mask, "fwd_63d_pct"].dropna()
        sub_dd = df.loc[mask, "fwd_63d_trough_pct"].dropna()
        results.append(
            {
                "bucket_id": key,
                "label": label,
                "days_1m": int(len(sub21)),
                "days_3m": int(len(sub63)),
                "median_1m_pct": round(float(sub21.median()), 2) if len(sub21) else None,
                "mean_1m_pct": round(float(sub21.mean()), 2) if len(sub21) else None,
                "p10_1m_pct": round(float(np.percentile(sub21, 10)), 2) if len(sub21) >= 5 else None,
                "hit_rate_1m_pct": round(float((sub21 > 0).mean() * 100.0), 1) if len(sub21) else None,
                "median_3m_pct": round(float(sub63.median()), 2) if len(sub63) else None,
                "mean_3m_pct": round(float(sub63.mean()), 2) if len(sub63) else None,
                "p10_3m_pct": round(float(np.percentile(sub63, 10)), 2) if len(sub63) >= 5 else None,
                "p90_3m_pct": round(float(np.percentile(sub63, 90)), 2) if len(sub63) >= 5 else None,
                "hit_rate_3m_pct": round(float((sub63 > 0).mean() * 100.0), 1) if len(sub63) else None,
                "avg_3m_trough_dd_pct": round(float(sub_dd.mean()), 2) if len(sub_dd) else None,
            }
        )
    return results


def _target_weight_from_pit(z_pit: float, dz_1m: float) -> Tuple[float, str]:
    """Strictly causal positioning-regime target SPY allocation weight (unlevered 35%-100% risk overlay)."""
    if pd.isna(z_pit):
        return 1.00, "Core Long (100%)"
    if z_pit <= CROWDED_SHORT_THRESHOLD:
        return 1.00, "Contrarian Buy Signal (100%)"
    if z_pit >= CROWDED_LONG_THRESHOLD:
        if pd.notna(dz_1m) and dz_1m < -0.15:
            return 0.35, "Crowded Unwind Defensive (35%)"
        return 0.55, "Crowded Long Trim (55%)"
    if z_pit >= AMBER_LONG_THRESHOLD:
        return 0.75, "Amber Stretched Trim (75%)"
    return 1.00, "Core Long (100%)"


def _compute_perf_metrics(ret: pd.Series, bench_ret: pd.Series, weight: pd.Series) -> Dict[str, Any]:
    """Compute institutional performance & risk metrics for a return stream vs benchmark."""
    r = ret.dropna()
    b = bench_ret.reindex(r.index).fillna(0.0)
    w = weight.reindex(r.index).ffill().fillna(1.0)
    n = len(r)
    if n < 20:
        return {}

    years = n / 252.0
    eq = (1.0 + r).cumprod()
    beq = (1.0 + b).cumprod()

    total_ret = float(eq.iloc[-1] - 1.0)
    bench_total = float(beq.iloc[-1] - 1.0)
    cagr = float(eq.iloc[-1] ** (1.0 / years) - 1.0) if years > 0 else 0.0
    bench_cagr = float(beq.iloc[-1] ** (1.0 / years) - 1.0) if years > 0 else 0.0

    ann_vol = float(r.std(ddof=1) * np.sqrt(252.0))
    bench_vol = float(b.std(ddof=1) * np.sqrt(252.0))
    sharpe = float((r.mean() * 252.0) / ann_vol) if ann_vol > 1e-12 else 0.0
    bench_sharpe = float((b.mean() * 252.0) / bench_vol) if bench_vol > 1e-12 else 0.0

    downside = r[r < 0.0]
    down_vol = float(np.sqrt((downside ** 2).mean()) * np.sqrt(252.0)) if len(downside) else 1e-12
    sortino = float((r.mean() * 252.0) / down_vol) if down_vol > 1e-12 else 0.0

    dd = eq / eq.cummax() - 1.0
    bdd = beq / beq.cummax() - 1.0
    max_dd = float(dd.min())
    bench_max_dd = float(bdd.min())
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0
    bench_calmar = float(bench_cagr / abs(bench_max_dd)) if abs(bench_max_dd) > 1e-12 else 0.0

    # 21-day rolling return 5% CVaR (left-tail protection metric)
    r21 = (1.0 + r).rolling(21).apply(np.prod, raw=True) - 1.0
    b21 = (1.0 + b).rolling(21).apply(np.prod, raw=True) - 1.0
    r21_clean = r21.dropna()
    b21_clean = b21.dropna()
    cvar5 = float(r21_clean[r21_clean <= np.percentile(r21_clean, 5)].mean()) if len(r21_clean) >= 20 else 0.0
    bench_cvar5 = float(b21_clean[b21_clean <= np.percentile(b21_clean, 5)].mean()) if len(b21_clean) >= 20 else 0.0

    turnover_ann = float(w.diff().abs().fillna(0.0).sum() / years) if years > 0 else 0.0
    avg_weight = float(w.mean())

    return {
        "start_date": r.index[0].strftime("%Y-%m-%d"),
        "end_date": r.index[-1].strftime("%Y-%m-%d"),
        "trading_days": int(n),
        "strategy_total_return_pct": round(total_ret * 100.0, 2),
        "benchmark_total_return_pct": round(bench_total * 100.0, 2),
        "strategy_cagr_pct": round(cagr * 100.0, 2),
        "benchmark_cagr_pct": round(bench_cagr * 100.0, 2),
        "strategy_vol_pct": round(ann_vol * 100.0, 2),
        "benchmark_vol_pct": round(bench_vol * 100.0, 2),
        "strategy_sharpe": round(sharpe, 2),
        "benchmark_sharpe": round(bench_sharpe, 2),
        "strategy_sortino": round(sortino, 2),
        "strategy_max_dd_pct": round(max_dd * 100.0, 2),
        "benchmark_max_dd_pct": round(bench_max_dd * 100.0, 2),
        "strategy_calmar": round(calmar, 2),
        "benchmark_calmar": round(bench_calmar, 2),
        "strategy_cvar5_1m_pct": round(cvar5 * 100.0, 2),
        "benchmark_cvar5_1m_pct": round(bench_cvar5 * 100.0, 2),
        "annual_turnover_x": round(turnover_ann, 2),
        "avg_equity_weight_pct": round(avg_weight * 100.0, 1),
        "dd_reduction_pct": round((abs(bench_max_dd) - abs(max_dd)) * 100.0, 2),
    }


def run_tactical_backtest(pos: PositioningResult) -> BacktestResult:
    """Run strictly causal PIT tactical US equity positioning backtest with 5 bps tx cost and 70/30 IS/OOS."""
    daily = pos.daily.copy()
    fwd_risk = compute_forward_return_risk(daily)

    df = daily[["spx_close", "spy_adj_close", "combined_z_pit", "combined_change_1m_pit"]].dropna(
        subset=["spy_adj_close", "combined_z_pit"]
    ).copy()

    # Drop initial warmup days if we have plenty of history so expanding stats are mature
    if len(df) > BACKTEST_WARMUP_DAYS + 252:
        df = df.iloc[BACKTEST_WARMUP_DAYS:].copy()

    spy_ret = df["spy_adj_close"].pct_change().fillna(0.0)

    # Strictly causal weight schedule with 5-day minimum hold debounce to avoid noisy flip-flops
    weights: List[float] = []
    tiers: List[str] = []
    ledger: List[Dict[str, Any]] = []

    current_w = 1.00
    current_tier = "Core Long (100%)"
    days_since_change = 10

    for dt, row in df.iterrows():
        raw_w, raw_tier = _target_weight_from_pit(row["combined_z_pit"], row["combined_change_1m_pit"])
        if raw_w != current_w and days_since_change >= 5:
            prev_w = current_w
            current_w = raw_w
            current_tier = raw_tier
            days_since_change = 0
            ledger.append(
                {
                    "date": dt.strftime("%Y-%m-%d"),
                    "spx": round(float(row["spx_close"]), 2),
                    "z_pit": round(float(row["combined_z_pit"]), 2),
                    "change_1m": round(float(row["combined_change_1m_pit"]), 2) if pd.notna(row["combined_change_1m_pit"]) else 0.0,
                    "prev_weight_pct": int(round(prev_w * 100)),
                    "new_weight_pct": int(round(current_w * 100)),
                    "tier": current_tier,
                }
            )
        else:
            days_since_change += 1
        weights.append(current_w)
        tiers.append(current_tier)

    w_series = pd.Series(weights, index=df.index, name="target_weight")
    w_prev = w_series.shift(1).fillna(1.0)
    turnover = (w_series - w_prev).abs()
    # Strictly causal: weight decided at t-1 close earns bar t return, minus 5 bps one-way cost on turnover
    strat_ret = w_prev * spy_ret - TX_COST_RATE * turnover

    strat_eq = 100.0 * (1.0 + strat_ret).cumprod()
    bench_eq = 100.0 * (1.0 + spy_ret).cumprod()
    strat_dd = (strat_eq / strat_eq.cummax() - 1.0) * 100.0
    bench_dd = (bench_eq / bench_eq.cummax() - 1.0) * 100.0

    bt_frame = pd.DataFrame(
        {
            "spy_ret": spy_ret,
            "strat_ret": strat_ret,
            "target_weight": w_series,
            "tier": tiers,
            "strat_equity": strat_eq,
            "bench_equity": bench_eq,
            "strat_dd_pct": strat_dd,
            "bench_dd_pct": bench_dd,
        },
        index=df.index,
    )

    split_idx = int(len(bt_frame) * IS_OOS_SPLIT_RATIO)
    split_date = bt_frame.index[split_idx].strftime("%Y-%m-%d")

    metrics_full = _compute_perf_metrics(bt_frame["strat_ret"], bt_frame["spy_ret"], bt_frame["target_weight"])
    metrics_is = _compute_perf_metrics(
        bt_frame["strat_ret"].iloc[:split_idx],
        bt_frame["spy_ret"].iloc[:split_idx],
        bt_frame["target_weight"].iloc[:split_idx],
    )
    metrics_oos = _compute_perf_metrics(
        bt_frame["strat_ret"].iloc[split_idx:],
        bt_frame["spy_ret"].iloc[split_idx:],
        bt_frame["target_weight"].iloc[split_idx:],
    )

    return BacktestResult(
        forward_risk_buckets=fwd_risk,
        strategy_frame=bt_frame,
        metrics_full=metrics_full,
        metrics_is=metrics_is,
        metrics_oos=metrics_oos,
        split_date=split_date,
        rebalance_ledger=ledger,
    )


def _clean_float(v: Any, digits: int = 3) -> Any:
    if v is None:
        return None
    try:
        fv = float(v)
        if math.isnan(fv) or math.isinf(fv):
            return None
        return round(fv, digits)
    except (TypeError, ValueError):
        return None


def _series_to_list(s: pd.Series, digits: int = 3) -> List[Any]:
    return [_clean_float(v, digits) for v in s.tolist()]


def build_and_save_payload(
    ds: MarketDataset,
    pos: PositioningResult,
    bt: BacktestResult,
    payload_path: Path = DASHBOARD_PAYLOAD_PATH,
    csv_path: Path = POSITIONING_CSV_PATH,
) -> Dict[str, Any]:
    """Serialize complete positioning, forecast, crowding grid, and backtest payload to JSON & CSV."""
    daily = pos.daily
    comb = pos.combined_views
    latest_dt = daily.index[-1]
    latest_row = daily.iloc[-1]

    # Cohort KPI snapshots
    cohorts_summary: List[Dict[str, Any]] = []
    cohort_series_payload: Dict[str, Dict[str, List[Any]]] = {}
    for spec in COHORT_SPECS:
        cdf = pos.cohort_views[spec.id]
        z_all_now = _clean_float(cdf["z_all"].iloc[-1], 2)
        z_pit_now = _clean_float(cdf["z_pit"].iloc[-1], 2)
        z_5y_now = _clean_float(cdf["z_5y"].iloc[-1], 2)
        z_2y_now = _clean_float(cdf["z_2y"].iloc[-1], 2)
        z_1m_ago = _clean_float(cdf["z_all"].iloc[-21], 2) if len(cdf) > 21 else z_all_now
        dz_1m = round((z_all_now or 0.0) - (z_1m_ago or 0.0), 2)
        pct_now = int(round(float(cdf["pct_all"].iloc[-1]))) if pd.notna(cdf["pct_all"].iloc[-1]) else 50
        regime_c = "CROWDED_LONG" if (z_all_now or 0.0) >= 1.5 else (
            "AMBER_LONG" if (z_all_now or 0.0) >= 1.25 else (
                "CROWDED_SHORT" if (z_all_now or 0.0) <= -1.5 else (
                    "AMBER_SHORT" if (z_all_now or 0.0) <= -1.25 else "NEUTRAL"
                )
            )
        )
        cohorts_summary.append(
            {
                "id": spec.id,
                "name": spec.name,
                "short_name": spec.short_name,
                "investor_category": spec.investor_category,
                "investor_type": spec.investor_type,
                "weight_pct": int(round(spec.weight * 100)),
                "color": spec.color,
                "description": spec.description,
                "z_all": z_all_now,
                "z_pit": z_pit_now,
                "z_5y": z_5y_now,
                "z_2y": z_2y_now,
                "change_1m": dz_1m,
                "percentile": pct_now,
                "regime": regime_c,
                "status_label": regime_display_label(regime_c),
                "weighted_contribution_all": round((z_all_now or 0.0) * spec.weight, 3),
                "weighted_contribution_pit": round((z_pit_now or 0.0) * spec.weight, 3),
            }
        )
        cohort_series_payload[spec.id] = {
            "z_all": _series_to_list(cdf["z_all"], 3),
            "z_pit": _series_to_list(cdf["z_pit"], 3),
            "z_5y": _series_to_list(cdf["z_5y"], 3),
            "z_2y": _series_to_list(cdf["z_2y"], 3),
        }

    # Current tactical strategy stance
    latest_bt = bt.strategy_frame.iloc[-1]

    dates_str = [d.strftime("%Y-%m-%d") for d in daily.index]
    bt_dates_str = [d.strftime("%Y-%m-%d") for d in bt.strategy_frame.index]

    z_all_cur = _clean_float(comb["z_all"].iloc[-1], 2)
    z_pit_cur = _clean_float(comb["z_pit"].iloc[-1], 2)
    z_5y_cur = _clean_float(comb["z_5y"].iloc[-1], 2)
    z_2y_cur = _clean_float(comb["z_2y"].iloc[-1], 2)
    chg_1m_all = _clean_float(comb["change_1m_all"].iloc[-1], 2)
    chg_1m_pit = _clean_float(comb["change_1m_pit"].iloc[-1], 2)
    pct_all_cur = int(round(float(comb["pct_all"].iloc[-1]))) if pd.notna(comb["pct_all"].iloc[-1]) else 50
    pct_pit_cur = int(round(float(comb["pct_pit"].iloc[-1]))) if pd.notna(comb["pct_pit"].iloc[-1]) else 50
    reg_all_cur = str(comb["regime_all"].iloc[-1])
    reg_pit_cur = str(comb["regime_pit"].iloc[-1])

    payload: Dict[str, Any] = {
        "meta": {
            "project": "US Equity Positioning Tracker",
            "as_of_date": latest_dt.strftime("%Y-%m-%d"),
            "built_at_hkt": datetime.now(timezone.utc).astimezone(ZoneInfo(DEFAULT_TIMEZONE)).strftime("%Y-%m-%d %H:%M %Z"),
            "github_repo": os.environ.get("GITHUB_REPOSITORY", "msmwong/project-v-us-equity-positioning"),
            "workflow_file": "daily_positioning.yml",
            "history_start": dates_str[0],
            "trading_days": len(dates_str),
            "tx_cost_bps": TX_COST_BPS,
            "crowded_long_threshold": CROWDED_LONG_THRESHOLD,
            "amber_long_threshold": AMBER_LONG_THRESHOLD,
            "crowded_short_threshold": CROWDED_SHORT_THRESHOLD,
            "sources": ds.source_meta,
        },
        "snapshot": {
            "spx_close": _clean_float(latest_row["spx_close"], 2),
            "spx_1d_pct": _clean_float((daily["spx_close"].iloc[-1] / daily["spx_close"].iloc[-2] - 1.0) * 100.0, 2),
            "spx_1m_pct": _clean_float((daily["spx_close"].iloc[-1] / daily["spx_close"].iloc[-22] - 1.0) * 100.0, 2),
            "vix": _clean_float(latest_row["vix"], 2),
            "combined_z_all": z_all_cur,
            "combined_z_pit": z_pit_cur,
            "combined_z_5y": z_5y_cur,
            "combined_z_2y": z_2y_cur,
            "change_1m_all": chg_1m_all,
            "change_1m_pit": chg_1m_pit,
            "percentile_all": pct_all_cur,
            "percentile_pit": pct_pit_cur,
            "regime_all": reg_all_cur,
            "regime_pit": reg_pit_cur,
            "status_label_all": regime_display_label(reg_all_cur),
            "status_label_pit": regime_display_label(reg_pit_cur),
            "cta_exposure_pct_aum": _clean_float(latest_row["cta_exposure_pct_aum"], 1),
            "vol_ctrl_alloc_pct": _clean_float(latest_row["vol_ctrl_alloc_pct"], 1),
            "risk_parity_alloc_pct": _clean_float(latest_row["risk_parity_alloc_pct"], 1),
            "tactical_weight_pct": int(round(float(latest_bt["target_weight"]) * 100)),
            "tactical_tier": str(latest_bt["tier"]),
        },
        "timeseries": {
            "dates": dates_str,
            "spx": _series_to_list(daily["spx_close"], 2),
            "ndx": _series_to_list(daily["ndx_close"], 2) if "ndx_close" in daily.columns else [],
            "vix": _series_to_list(daily["vix"], 2),
            "combined": {
                "z_all": _series_to_list(comb["z_all"], 3),
                "z_pit": _series_to_list(comb["z_pit"], 3),
                "z_5y": _series_to_list(comb["z_5y"], 3),
                "z_2y": _series_to_list(comb["z_2y"], 3),
                "pct_all": _series_to_list(comb["pct_all"], 1),
            },
            "systematic_alloc": {
                "cta_pct_aum": _series_to_list(pos.cta_exposure_pct_aum, 1),
                "vol_ctrl_pct": _series_to_list(pos.vol_ctrl_alloc_pct, 1),
                "risk_parity_pct": _series_to_list(pos.risk_parity_alloc_pct, 1),
            },
            "cohorts": cohort_series_payload,
        },
        "cohorts": cohorts_summary,
        "systematic_scenarios": pos.systematic_scenarios,
        "cftc_weekly_flows": pos.cftc_weekly_flows,
        "sector_crowding": pos.sector_crowding,
        "forward_risk": bt.forward_risk_buckets,
        "backtest": {
            "split_date": bt.split_date,
            "metrics_full": bt.metrics_full,
            "metrics_is": bt.metrics_is,
            "metrics_oos": bt.metrics_oos,
            "dates": bt_dates_str,
            "strat_equity": _series_to_list(bt.strategy_frame["strat_equity"], 2),
            "bench_equity": _series_to_list(bt.strategy_frame["bench_equity"], 2),
            "strat_dd_pct": _series_to_list(bt.strategy_frame["strat_dd_pct"], 2),
            "bench_dd_pct": _series_to_list(bt.strategy_frame["bench_dd_pct"], 2),
            "target_weight_pct": [int(round(w * 100)) for w in bt.strategy_frame["target_weight"].tolist()],
            "rebalance_ledger": bt.rebalance_ledger[-40:][::-1],  # Latest 40 rebalances newest first
            "total_rebalances": len(bt.rebalance_ledger),
        },
    }

    payload_path.parent.mkdir(parents=True, exist_ok=True)
    payload_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(csv_path, index_label="date")

    return payload
