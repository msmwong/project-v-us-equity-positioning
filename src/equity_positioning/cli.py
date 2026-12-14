"""Command-line interface (`eq-pos`) for US Equity Positioning Tracker."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import List, Optional

from equity_positioning.alerts import (
    dispatch_email,
    load_json_state,
    render_alert_email,
    render_weekly_email,
)
from equity_positioning.backtest import build_and_save_payload, run_tactical_backtest
from equity_positioning.config import (
    DASHBOARD_PAYLOAD_PATH,
    DEFAULT_RECIPIENT_EMAIL,
    POSITIONING_STATE_PATH,
)
from equity_positioning.dashboard_builder import build_dashboard
from equity_positioning.data_loader import load_all_market_data
from equity_positioning.models import compute_us_equity_positioning


def _load_payload(path: Path = DASHBOARD_PAYLOAD_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Payload not found at {path}. Run `eq-pos run` first to generate positioning outputs."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def cmd_run(args: argparse.Namespace) -> int:
    ds = load_all_market_data(refresh=args.refresh)
    pos = compute_us_equity_positioning(ds)
    bt = run_tactical_backtest(pos)
    payload = build_and_save_payload(ds, pos, bt)
    out_html = build_dashboard()

    snap = payload["snapshot"]
    m_full = payload["backtest"]["metrics_full"]
    print(f"US Equity Positioning Pipeline Complete ({payload['meta']['as_of_date']})")
    print(
        f"  Combined Positioning (All): {snap['combined_z_all']:+.2f}σ "
        f"({snap['percentile_all']}th pct, {snap['status_label_all']}) | 1M Δσ: {snap['change_1m_all']:+.2f}σ"
    )
    print(
        f"  Combined Positioning (PIT): {snap['combined_z_pit']:+.2f}σ "
        f"({snap['percentile_pit']}th pct, {snap['status_label_pit']})"
    )
    print(
        f"  Systematic Allocations    : CTA {snap['cta_exposure_pct_aum']:+.1f}% AUM | "
        f"10% Vol-Ctrl {snap['vol_ctrl_alloc_pct']:.1f}% | Risk Parity {snap['risk_parity_alloc_pct']:.1f}%"
    )
    print(
        f"  Tactical Backtest (PIT)   : CAGR {m_full['strategy_cagr_pct']:.2f}% vs SPY {m_full['benchmark_cagr_pct']:.2f}% | "
        f"Sharpe {m_full['strategy_sharpe']:.2f} vs {m_full['benchmark_sharpe']:.2f} | "
        f"MaxDD {m_full['strategy_max_dd_pct']:.2f}% vs {m_full['benchmark_max_dd_pct']:.2f}%"
    )
    print(f"  Dashboard HTML            : {out_html}")
    return 0


def cmd_weekly(args: argparse.Namespace) -> int:
    payload = _load_payload()
    rendered = render_weekly_email(payload)
    rec = dispatch_email(
        rendered=rendered,
        payload=payload,
        mode=args.mode,
        recipient=args.to or DEFAULT_RECIPIENT_EMAIL,
        force=args.force,
    )
    print(f"[weekly] status={rec['status']} | subject={rec['subject']} | preview={rec['preview_file']}")
    return 0


def cmd_alert(args: argparse.Namespace) -> int:
    payload = _load_payload()
    prev_state = load_json_state(POSITIONING_STATE_PATH, None)
    rendered = render_alert_email(payload, prev_state=prev_state, force=args.force)
    rec = dispatch_email(
        rendered=rendered,
        payload=payload,
        mode=args.mode,
        recipient=args.to or DEFAULT_RECIPIENT_EMAIL,
        force=args.force,
    )
    print(
        f"[alert] status={rec['status']} | triggers={rec['trigger_count']} | "
        f"subject={rec['subject']} | preview={rec['preview_file']}"
    )
    return 0


def cmd_dashboard(_args: argparse.Namespace) -> int:
    out_html = build_dashboard()
    print(f"Rebuilt interactive dashboard: {out_html} ({out_html.stat().st_size / 1024:.1f} KB)")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="eq-pos",
        description="US Equity Positioning Tracker: Multi-Cohort Crowding Analytics & Causal PIT Backtester",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose logging")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run full data ingestion, positioning models, backtest, and dashboard build")
    p_run.add_argument("--refresh", action="store_true", help="Force fresh download from public APIs (ignore cache)")
    p_run.set_defaults(func=cmd_run)

    p_dash = sub.add_parser("dashboard", help="Rebuild standalone interactive HTML dashboard from cached payload")
    p_dash.set_defaults(func=cmd_dashboard)

    for name, fn, help_txt in (
        ("weekly", cmd_weekly, "Render or dispatch Monday Weekly US Equity Positioning Briefing"),
        ("alert", cmd_alert, "Check crowding thresholds (±1.25σ / ±1.50σ / ±1.0σ 1M) and render/dispatch alert"),
    ):
        p = sub.add_parser(name, help=help_txt)
        p.add_argument("--mode", choices=["dry-run", "draft", "send", "smtp"], default="dry-run")
        p.add_argument("--to", default=DEFAULT_RECIPIENT_EMAIL, help="Recipient email address(es), comma-separated")
        p.add_argument("--force", action="store_true", help="Bypass trigger check and deduplication")
        p.set_defaults(func=fn)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
