"""Unit, causality (zero look-ahead), backtest reconciliation, and alerting tests for US Equity Positioning Tracker."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from equity_positioning.alerts import detect_crowding_triggers, render_alert_email, render_weekly_email
from equity_positioning.backtest import build_and_save_payload, run_tactical_backtest
from equity_positioning.config import COHORT_SPECS
from equity_positioning.data_loader import MarketDataset
from equity_positioning.models import (
    classify_crowding_regime,
    compute_us_equity_positioning,
)


def _make_synthetic_dataset(n_days: int = 1600, seed: int = 42) -> MarketDataset:
    """Create a deterministic multi-source synthetic MarketDataset spanning 2008..2014+ for fast unit tests."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2008-01-02", periods=n_days)

    def _gbm(s0: float, mu: float, sigma: float) -> pd.Series:
        r = rng.normal(mu / 252.0, sigma / np.sqrt(252.0), size=n_days)
        return pd.Series(s0 * np.exp(np.cumsum(r)), index=dates)

    spy = _gbm(140.0, 0.08, 0.17)
    adj_cols = {
        "^GSPC": spy * 10.0,
        "^NDX": _gbm(1800.0, 0.12, 0.22),
        "SPY": spy,
        "QQQ": _gbm(45.0, 0.11, 0.21),
        "IWM": _gbm(75.0, 0.07, 0.22),
        "TLT": _gbm(95.0, 0.03, 0.13),
        "IEF": _gbm(88.0, 0.02, 0.07),
        "HYG": _gbm(80.0, 0.05, 0.10),
        "LQD": _gbm(100.0, 0.03, 0.07),
        "QAI": _gbm(26.0, 0.04, 0.06),
        "SSO": _gbm(40.0, 0.12, 0.34),
        "SDS": _gbm(60.0, -0.14, 0.34),
        "QLD": _gbm(30.0, 0.16, 0.42),
        "QID": _gbm(70.0, -0.18, 0.42),
        "TQQQ": _gbm(20.0, 0.20, 0.60),
        "SQQQ": _gbm(90.0, -0.25, 0.60),
        "UPRO": _gbm(25.0, 0.15, 0.50),
        "SPXU": _gbm(85.0, -0.20, 0.50),
        "QUAL": _gbm(55.0, 0.09, 0.16),
        "MTUM": _gbm(55.0, 0.10, 0.18),
        "VLUE": _gbm(55.0, 0.07, 0.18),
        "USMV": _gbm(40.0, 0.07, 0.12),
        "IWF": _gbm(60.0, 0.10, 0.18),
        "IWD": _gbm(65.0, 0.07, 0.17),
        "RSP": _gbm(45.0, 0.08, 0.18),
        "XLK": _gbm(28.0, 0.12, 0.20),
        "SMH": _gbm(32.0, 0.13, 0.25),
        "XLF": _gbm(20.0, 0.06, 0.22),
        "XLY": _gbm(35.0, 0.09, 0.19),
        "XLP": _gbm(30.0, 0.06, 0.12),
        "XLU": _gbm(32.0, 0.05, 0.14),
        "XLV": _gbm(35.0, 0.08, 0.15),
        "XLI": _gbm(34.0, 0.08, 0.19),
        "XLE": _gbm(60.0, 0.04, 0.24),
        "XLB": _gbm(35.0, 0.06, 0.21),
    }
    adj_close = pd.DataFrame(adj_cols, index=dates)
    close = adj_close.copy()
    volume = pd.DataFrame(
        {sym: rng.uniform(5e6, 8e7, size=n_days) for sym in adj_cols},
        index=dates,
    )
    dollar_volume = close * volume

    vix = pd.Series(np.clip(18.0 + np.cumsum(rng.normal(0, 0.5, size=n_days)), 10.0, 65.0), index=dates)
    vix3m = (vix * rng.uniform(1.02, 1.15, size=n_days)).clip(11.0, 60.0)
    skew = pd.Series(np.clip(130.0 + rng.normal(0, 8.0, size=n_days), 105.0, 165.0), index=dates)
    cboe = pd.DataFrame({"VIX": vix, "VIX3M": vix3m, "SKEW": skew}, index=dates)

    # Weekly CFTC TFF synthetic series
    wk_dates = dates[::5]
    cftc_weekly = pd.DataFrame(
        {
            "us_lev_net_pct_oi": np.clip(np.cumsum(rng.normal(0, 1.5, size=len(wk_dates))), -30, 30),
            "us_am_net_pct_oi": np.clip(25.0 + np.cumsum(rng.normal(0, 1.0, size=len(wk_dates))), -10, 60),
            "us_dealer_net_pct_oi": np.clip(-15.0 + rng.normal(0, 4.0, size=len(wk_dates)), -40, 20),
            "us_nonrept_net_pct_oi": np.clip(rng.normal(2.0, 5.0, size=len(wk_dates)), -20, 20),
            "us_lev_new_long_pct_oi": rng.uniform(0, 3, size=len(wk_dates)),
            "us_lev_closed_short_pct_oi": rng.uniform(0, 2, size=len(wk_dates)),
            "us_lev_closed_long_pct_oi": -rng.uniform(0, 2.5, size=len(wk_dates)),
            "us_lev_new_short_pct_oi": -rng.uniform(0, 2.5, size=len(wk_dates)),
            "us_lev_net_flow_pct_oi": rng.normal(0, 2.0, size=len(wk_dates)),
        },
        index=wk_dates,
    )
    cftc_daily = cftc_weekly.reindex(dates).ffill()

    # FINRA synthetic monthly margin debt
    finra_daily = pd.DataFrame(
        {
            "margin_debit": np.linspace(300_000, 700_000, n_days),
            "free_credit": np.linspace(150_000, 300_000, n_days),
            "net_margin_balance": np.linspace(150_000, 400_000, n_days),
            "margin_yoy_pct": np.sin(np.linspace(0, 8, n_days)) * 20.0 + 5.0,
            "margin_6m_pct": np.cos(np.linspace(0, 8, n_days)) * 12.0 + 3.0,
        },
        index=dates,
    )

    return MarketDataset(
        calendar=dates,
        adj_close=adj_close,
        close=close,
        volume=volume,
        dollar_volume=dollar_volume,
        cboe=cboe,
        cftc_daily=cftc_daily,
        cftc_weekly_raw=cftc_weekly,
        finra_daily=finra_daily,
        source_meta={"as_of_date": dates[-1].strftime("%Y-%m-%d"), "calendar_start": dates[0].strftime("%Y-%m-%d")},
    )


def _truncate_dataset(ds: MarketDataset, cutoff_idx: int) -> MarketDataset:
    cal = ds.calendar[:cutoff_idx]
    last_dt = cal[-1]
    return MarketDataset(
        calendar=cal,
        adj_close=ds.adj_close.iloc[:cutoff_idx].copy(),
        close=ds.close.iloc[:cutoff_idx].copy(),
        volume=ds.volume.iloc[:cutoff_idx].copy(),
        dollar_volume=ds.dollar_volume.iloc[:cutoff_idx].copy(),
        cboe=ds.cboe.iloc[:cutoff_idx].copy(),
        cftc_daily=ds.cftc_daily.iloc[:cutoff_idx].copy(),
        cftc_weekly_raw=ds.cftc_weekly_raw.loc[ds.cftc_weekly_raw.index <= last_dt].copy(),
        finra_daily=ds.finra_daily.iloc[:cutoff_idx].copy(),
        source_meta=ds.source_meta,
    )


def test_cohort_weights_sum_to_one():
    total_w = sum(c.weight for c in COHORT_SPECS)
    assert abs(total_w - 1.0) < 1e-9


def test_crowding_threshold_classification():
    assert classify_crowding_regime(1.75) == "CROWDED_LONG"
    assert classify_crowding_regime(1.50) == "CROWDED_LONG"
    assert classify_crowding_regime(1.30) == "AMBER_LONG"
    assert classify_crowding_regime(0.00) == "NEUTRAL"
    assert classify_crowding_regime(-1.30) == "AMBER_SHORT"
    assert classify_crowding_regime(-1.50) == "CROWDED_SHORT"
    assert classify_crowding_regime(-2.10) == "CROWDED_SHORT"


def test_pit_zero_lookahead_causality():
    """End-truncation causality check: PIT Z-scores & tactical weights up to bar T must be identical
    whether computed on data truncated at T or on the full future dataset."""
    full_ds = _make_synthetic_dataset(n_days=1600)
    trunc_ds = _truncate_dataset(full_ds, cutoff_idx=1300)

    pos_full = compute_us_equity_positioning(full_ds)
    pos_trunc = compute_us_equity_positioning(trunc_ds)

    common_idx = pos_trunc.daily.index
    # Check Combined PIT Z-score, 2Y/5Y rolling Z-scores, and CTA/Vol-Control allocations
    for col in ("combined_z_pit", "combined_z_2y", "combined_z_5y", "cta_exposure_pct_aum", "vol_ctrl_alloc_pct"):
        s_full = pos_full.daily.loc[common_idx, col].dropna()
        s_trunc = pos_trunc.daily.loc[common_idx, col].dropna()
        aligned_idx = s_full.index.intersection(s_trunc.index)
        assert len(aligned_idx) > 200
        np.testing.assert_allclose(
            s_full.loc[aligned_idx].to_numpy(),
            s_trunc.loc[aligned_idx].to_numpy(),
            rtol=1e-10,
            atol=1e-10,
            err_msg=f"Look-ahead leak detected in column {col}!",
        )

    # Check tactical backtest weights are strictly causal up to truncation date
    bt_full = run_tactical_backtest(pos_full)
    bt_trunc = run_tactical_backtest(pos_trunc)
    bt_idx = bt_trunc.strategy_frame.index.intersection(bt_full.strategy_frame.index)
    assert len(bt_idx) > 100
    np.testing.assert_allclose(
        bt_full.strategy_frame.loc[bt_idx, "target_weight"].to_numpy(),
        bt_trunc.strategy_frame.loc[bt_idx, "target_weight"].to_numpy(),
        rtol=0.0,
        atol=0.0,
        err_msg="Look-ahead leak detected in tactical backtest target weights!",
    )


def test_systematic_scenario_forecasts_and_payload(tmp_path):
    ds = _make_synthetic_dataset(n_days=1500)
    pos = compute_us_equity_positioning(ds)
    bt = run_tactical_backtest(pos)

    # 7 SPX scenarios from -5% to +5%
    assert len(pos.systematic_scenarios) == 7
    down5 = pos.systematic_scenarios[0]
    up5 = pos.systematic_scenarios[-1]
    assert down5["spx_move_pct"] == -5.0
    assert up5["spx_move_pct"] == 5.0
    # In a +5% rally vs -5% selloff, CTAs must project higher exposure on the rally
    assert up5["cta_new_pct_aum"] > down5["cta_new_pct_aum"]

    # Sector crowding grid populated
    assert len(pos.sector_crowding) == 18

    # Serialize payload and test weekly & alert email rendering
    payload_path = tmp_path / "payload.json"
    csv_path = tmp_path / "daily.csv"
    payload = build_and_save_payload(ds, pos, bt, payload_path=payload_path, csv_path=csv_path)
    assert payload_path.exists()
    assert csv_path.exists()

    # NDX series feeds the −1.5σ washout study and must stay aligned with the dashboard calendar
    ts = payload["timeseries"]
    assert len(ts["ndx"]) == len(ts["dates"]) == len(ts["spx"])
    assert sum(v is not None for v in ts["ndx"]) > 0.95 * len(ts["dates"])

    # Dashboard bundles the washout episode table + SPX/NDX event charts
    from equity_positioning.dashboard_builder import build_dashboard
    html_path = build_dashboard(payload_path=payload_path, output_path=tmp_path / "dash.html", alert_history_path=None)
    html = html_path.read_text(encoding="utf-8")
    for marker in ("tblWashoutEpisodes", "chartWashoutSPX", "chartWashoutNDX", "function renderWashoutStudy"):
        assert marker in html

    weekly = render_weekly_email(payload)
    assert "[US Equity Positioning] Weekly Briefing" in weekly.subject
    assert "Disaggregated US Equity Investor Cohorts" in weekly.html

    # Force a regime transition trigger via synthetic previous state
    fake_prev = {"regime_all": "CROWDED_SHORT", "tactical_weight_pct": 100}
    payload["snapshot"]["regime_all"] = "CROWDED_LONG"
    payload["snapshot"]["combined_z_all"] = 1.75
    payload["snapshot"]["tactical_weight_pct"] = 55
    triggers = detect_crowding_triggers(payload, prev_state=fake_prev)
    kinds = {t["kind"] for t in triggers}
    assert "REGIME_TRANSITION" in kinds
    assert "TACTICAL_REBALANCE" in kinds

    alert_email = render_alert_email(payload, prev_state=fake_prev)
    assert alert_email.should_send is True
    assert "[US Equity Positioning ALERT]" in alert_email.subject

    # Verify Contrarian Buy Signal Trigger when crossing <= -1.50σ
    prev_neutral = {"regime_all": "AMBER_SHORT", "tactical_weight_pct": 100}
    payload["snapshot"]["regime_all"] = "CROWDED_SHORT"
    payload["snapshot"]["combined_z_all"] = -1.62
    payload["snapshot"]["status_label_all"] = "Contrarian Buy Signal (≤ −1.5σ)"
    buy_triggers = detect_crowding_triggers(payload, prev_state=prev_neutral)
    assert buy_triggers[0]["kind"] == "CONTRARIAN_BUY_TRIGGER"
    assert buy_triggers[0]["severity"] == "BUY"
    buy_email = render_alert_email(payload, prev_state=prev_neutral)
    assert buy_email.should_send is True
    assert "CONTRARIAN BUY SIGNAL TRIGGERED" in buy_email.subject
    assert "CONTRARIAN BUY SIGNAL" in buy_email.html


def test_smtp_defaults_with_empty_env_vars(monkeypatch):
    """Ensure unset GitHub secrets (passed as empty strings) default cleanly to smtp.gmail.com:465."""
    from equity_positioning import alerts

    captured = {}

    class DummySMTP:
        def __init__(self, host, port, context=None, timeout=None):
            captured["host"] = host
            captured["port"] = port

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def login(self, user, pwd):
            captured["user"] = user
            captured["pwd"] = pwd

        def send_message(self, msg):
            captured["to"] = msg["To"]

    monkeypatch.setenv("SMTP_HOST", "")
    monkeypatch.setenv("SMTP_PORT", "")
    monkeypatch.setenv("SMTP_USER", "sender@example.com")
    monkeypatch.setenv("SMTP_PASS", "app-pass")
    monkeypatch.setattr(alerts.smtplib, "SMTP_SSL", DummySMTP)

    alerts._send_via_smtp("recipient@example.com", "Test Subject", "<p>Hi</p>")
    assert captured == {
        "host": "smtp.gmail.com",
        "port": 465,
        "user": "sender@example.com",
        "pwd": "app-pass",
        "to": "recipient@example.com",
    }
