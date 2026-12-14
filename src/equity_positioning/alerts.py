"""Jinja2 email rendering, crowding alert deduplication, and Gmail CLI / SMTP dispatch for US Equity Positioning Tracker."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import smtplib
import ssl
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

from jinja2 import Environment, FileSystemLoader, select_autoescape

from equity_positioning.config import (
    ALERT_HISTORY_PATH,
    DEFAULT_RECIPIENT_EMAIL,
    DEFAULT_TIMEZONE,
    MOMENTUM_ALERT_THRESHOLD,
    POSITIONING_STATE_PATH,
    PREVIEWS_DIR,
    TEMPLATES_DIR,
)

MAX_ALERT_HISTORY_ENTRIES = 100
VALID_MODES = ("dry-run", "draft", "send", "smtp")


@dataclass
class RenderedEmail:
    """Rendered HTML email container for preview or dispatch."""

    email_type: str  # "weekly" or "alert"
    as_of_date: str
    subject: str
    headline: str
    html: str
    triggers: List[Dict[str, Any]]
    fingerprint: str
    should_send: bool


def _now_hkt_str() -> str:
    return datetime.now(timezone.utc).astimezone(ZoneInfo(DEFAULT_TIMEZONE)).strftime(
        "%Y-%m-%d %H:%M:%S %Z"
    )


def _jinja_env(templates_dir: Path = TEMPLATES_DIR) -> Environment:
    return Environment(
        loader=FileSystemLoader(str(templates_dir)),
        autoescape=select_autoescape(["html", "xml"]),
    )


def load_json_state(path: Path, default: Any) -> Any:
    if not path.exists():
        return copy.deepcopy(default)
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_json_state(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)


def _snapshot_state(payload: Dict[str, Any]) -> Dict[str, Any]:
    snap = payload["snapshot"]
    return {
        "as_of_date": str(payload["meta"]["as_of_date"]),
        "updated_at_hkt": _now_hkt_str(),
        "combined_z_all": snap["combined_z_all"],
        "combined_z_pit": snap["combined_z_pit"],
        "regime_all": snap["regime_all"],
        "regime_pit": snap["regime_pit"],
        "tactical_weight_pct": snap["tactical_weight_pct"],
        "tactical_tier": snap["tactical_tier"],
        "cohorts": {c["id"]: {"z_all": c["z_all"], "regime": c["regime"]} for c in payload["cohorts"]},
    }


def detect_crowding_triggers(
    payload: Dict[str, Any],
    prev_state: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Detect crowding threshold crossings, tactical weight shifts, rapid momentum, or ±2σ cohort extremes."""
    snap = payload["snapshot"]
    ts = payload["timeseries"]
    triggers: List[Dict[str, Any]] = []

    z_all = snap["combined_z_all"]
    z_pit = snap["combined_z_pit"]
    reg_all = snap["regime_all"]
    reg_pit = snap["regime_pit"]
    dz_1m = snap["change_1m_all"] or 0.0

    # Compare against previous trading day in timeseries AND persisted state
    prev_z_all = ts["combined"]["z_all"][-2] if len(ts["combined"]["z_all"]) >= 2 else z_all
    prev_reg_state = prev_state.get("regime_all") if prev_state else None
    prev_w_state = prev_state.get("tactical_weight_pct") if prev_state else None

    # Helper to grab historical PIT <= -1.50σ forward 3M stats for contrarian buy context
    buy_bucket = next((b for b in payload.get("forward_risk", []) if b.get("bucket_id") == "CROWDED_SHORT"), None)
    buy_stats_note = ""
    if buy_bucket and buy_bucket.get("median_3m_pct") is not None and buy_bucket.get("hit_rate_3m_pct") is not None:
        buy_stats_note = (
            f" Historical causal PIT ≤ -1.50σ forward 3M SPX median: "
            f"{buy_bucket['median_3m_pct']:+.2f}% ({buy_bucket['hit_rate_3m_pct']:.1f}% positive hit rate)."
        )

    # 1. Combined Contrarian Buy Trigger & Crowding Regime Transition (crossing ±1.25σ or ±1.50σ)
    entered_buy = (prev_reg_state and prev_reg_state != "CROWDED_SHORT" and reg_all == "CROWDED_SHORT") or (
        reg_all == "CROWDED_SHORT" and prev_z_all is not None and prev_z_all > -1.50 >= z_all
    )
    if entered_buy:
        triggers.append(
            {
                "kind": "CONTRARIAN_BUY_TRIGGER",
                "severity": "BUY",
                "title": f"CONTRARIAN BUY SIGNAL TRIGGERED ({z_all:+.2f}σ ≤ -1.50σ)",
                "detail": (
                    f"Combined US Equity Positioning crossed into the ≤ -1.50σ contrarian buy zone at "
                    f"{z_all:+.2f}σ ({snap['percentile_all']}th pct; PIT {z_pit:+.2f}σ).{buy_stats_note}"
                ),
            }
        )
    elif prev_reg_state and prev_reg_state != reg_all:
        if reg_all == "AMBER_SHORT":
            dist = abs(z_all - (-1.50))
            triggers.append(
                {
                    "kind": "REGIME_TRANSITION",
                    "severity": "MEDIUM",
                    "title": f"Contrarian Buy Watch Active ({z_all:+.2f}σ · {dist:.2f}σ from -1.50σ Trigger)",
                    "detail": (
                        f"Combined Positioning entered the Buy Watch band ({prev_reg_state} -> {reg_all}) at "
                        f"{z_all:+.2f}σ ({snap['percentile_all']}th pct). Watching for ≤ -1.50σ buy trigger.{buy_stats_note}"
                    ),
                }
            )
        else:
            triggers.append(
                {
                    "kind": "REGIME_TRANSITION",
                    "severity": "HIGH" if "CROWDED" in reg_all else "MEDIUM",
                    "title": f"Combined Positioning Regime Shift: {prev_reg_state} -> {reg_all}",
                    "detail": (
                        f"US Equity Combined Positioning moved to {z_all:+.2f}σ "
                        f"({snap['percentile_all']}th pct, {snap['status_label_all']})."
                    ),
                }
            )
    elif reg_all in ("CROWDED_LONG", "AMBER_LONG", "AMBER_SHORT") and prev_z_all is not None:
        # Check single-day threshold breach even if state file is fresh
        breached_high = (prev_z_all < 1.50 <= z_all) or (prev_z_all < 1.25 <= z_all)
        breached_low_watch = prev_z_all > -1.25 >= z_all
        if breached_high or breached_low_watch:
            triggers.append(
                {
                    "kind": "THRESHOLD_BREACH",
                    "severity": "HIGH" if abs(z_all) >= 1.50 else "MEDIUM",
                    "title": f"Positioning Threshold Crossed ({snap['status_label_all']})",
                    "detail": f"Combined Z-score crossed from {prev_z_all:+.2f}σ to {z_all:+.2f}σ.",
                }
            )

    # 2. Rapid 1-Month Positioning Momentum Shift (|Δσ| >= 1.00σ)
    if abs(dz_1m) >= MOMENTUM_ALERT_THRESHOLD:
        direction = "Surge / Rapid Build-Up" if dz_1m > 0 else "Rapid Positioning Unwind"
        triggers.append(
            {
                "kind": "MOMENTUM_SHIFT",
                "severity": "MEDIUM",
                "title": f"1M Positioning {direction} ({dz_1m:+.2f}σ)",
                "detail": f"Combined Z-score shifted by {dz_1m:+.2f}σ over the past 20 trading days.",
            }
        )

    # 3. Causal PIT Tactical Weight Shift
    if prev_w_state is not None and int(prev_w_state) != int(snap["tactical_weight_pct"]):
        triggers.append(
            {
                "kind": "TACTICAL_REBALANCE",
                "severity": "HIGH",
                "title": f"Tactical SPY Target Weight Changed: {prev_w_state}% -> {snap['tactical_weight_pct']}%",
                "detail": f"PIT Combined Score ({z_pit:+.2f}σ, {reg_pit}) triggered tier '{snap['tactical_tier']}'.",
            }
        )

    # 4. Individual Cohort Extreme (|z| >= 2.0σ)
    for c in payload["cohorts"]:
        zc = c.get("z_all")
        if zc is not None and abs(zc) >= 2.0:
            triggers.append(
                {
                    "kind": "COHORT_EXTREME",
                    "severity": "MEDIUM",
                    "title": f"{c['short_name']} Extreme Positioning ({zc:+.2f}σ)",
                    "detail": f"{c['name']} sits at the {c['percentile']}th percentile ({c['status_label']}).",
                }
            )

    return triggers


def _compute_fingerprint(email_type: str, as_of_date: str, triggers: List[Dict[str, Any]]) -> str:
    raw = json.dumps({"type": email_type, "date": as_of_date, "triggers": triggers}, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def render_weekly_email(
    payload: Dict[str, Any],
    templates_dir: Path = TEMPLATES_DIR,
) -> RenderedEmail:
    """Render Monday Weekly US Equity Positioning Briefing HTML email."""
    snap = payload["snapshot"]
    as_of = str(payload["meta"]["as_of_date"])
    z_all = snap["combined_z_all"]
    status = snap["status_label_all"]
    subject = f"[US Equity Positioning] Weekly Briefing: {z_all:+.2f}σ ({status}) — {as_of}"
    headline = f"US Equity Positioning sits at {z_all:+.2f}σ ({snap['percentile_all']}th pct) — {status}"

    top_crowded = payload["sector_crowding"][:5]
    bottom_washed = payload["sector_crowding"][-5:][::-1]

    env = _jinja_env(templates_dir)
    tpl = env.get_template("email_weekly.html")
    html = tpl.render(
        meta=payload["meta"],
        snap=snap,
        cohorts=payload["cohorts"],
        scenarios=payload["systematic_scenarios"],
        top_crowded=top_crowded,
        bottom_washed=bottom_washed,
        backtest_full=payload["backtest"]["metrics_full"],
        generated_hkt=_now_hkt_str(),
        headline=headline,
    )
    fp = _compute_fingerprint("weekly", as_of, [{"z": z_all, "status": status}])
    return RenderedEmail(
        email_type="weekly",
        as_of_date=as_of,
        subject=subject,
        headline=headline,
        html=html,
        triggers=[],
        fingerprint=fp,
        should_send=True,
    )


def render_alert_email(
    payload: Dict[str, Any],
    prev_state: Optional[Dict[str, Any]] = None,
    force: bool = False,
    templates_dir: Path = TEMPLATES_DIR,
) -> RenderedEmail:
    """Render Event-Driven Contrarian Buy / Crowding Alert HTML email."""
    snap = payload["snapshot"]
    as_of = str(payload["meta"]["as_of_date"])
    triggers = detect_crowding_triggers(payload, prev_state=prev_state)
    should_send = bool(triggers) or force
    is_buy_signal = any(t.get("kind") == "CONTRARIAN_BUY_TRIGGER" for t in triggers)

    if triggers:
        lead = triggers[0]["title"]
    else:
        lead = f"Routine Positioning Check: {snap['combined_z_all']:+.2f}σ ({snap['status_label_all']})"

    subject = f"[US Equity Positioning ALERT] {lead} — {as_of}"
    env = _jinja_env(templates_dir)
    tpl = env.get_template("email_alert.html")
    html = tpl.render(
        meta=payload["meta"],
        snap=snap,
        triggers=triggers,
        is_buy_signal=is_buy_signal,
        cohorts=payload["cohorts"],
        scenarios=payload["systematic_scenarios"],
        generated_hkt=_now_hkt_str(),
        headline=lead,
    )
    fp = _compute_fingerprint("alert", as_of, triggers)
    return RenderedEmail(
        email_type="alert",
        as_of_date=as_of,
        subject=subject,
        headline=lead,
        html=html,
        triggers=triggers,
        fingerprint=fp,
        should_send=should_send,
    )


def _send_via_smtp(recipient: str, subject: str, html: str) -> None:
    host = (os.environ.get("SMTP_HOST") or "").strip() or "smtp.gmail.com"
    port_raw = (os.environ.get("SMTP_PORT") or "").strip()
    port = int(port_raw) if port_raw else 465
    user = (os.environ.get("SMTP_USER") or "").strip()
    password = (os.environ.get("SMTP_PASS") or os.environ.get("GMAIL_APP_PASSWORD") or "").strip()
    recipients = [r.strip() for r in str(recipient or "").split(",") if r.strip()]
    if not (user and password and recipients):
        raise RuntimeError("SMTP dispatch requires SMTP_USER, SMTP_PASS (or GMAIL_APP_PASSWORD), and recipient.")

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = user
    msg["To"] = ", ".join(recipients)
    msg.set_content("This email requires an HTML-capable client. Open the US Equity Positioning dashboard for full details.")
    msg.add_alternative(html, subtype="html")

    ctx = ssl.create_default_context()
    if port == 465:
        with smtplib.SMTP_SSL(host, port, context=ctx, timeout=20) as srv:
            srv.login(user, password)
            srv.send_message(msg)
    else:
        with smtplib.SMTP(host, port, timeout=20) as srv:
            srv.starttls(context=ctx)
            srv.login(user, password)
            srv.send_message(msg)


def _send_via_gmail_cli(recipient: str, subject: str, html: str, draft_only: bool = False) -> None:
    gmail_bin = shutil.which("gmail")
    if not gmail_bin:
        raise RuntimeError("`gmail` CLI binary not found on PATH.")
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tmp:
        tmp.write(html)
        html_path = tmp.name
    try:
        subcmd = "drafts" if draft_only else "send"
        cmd = [gmail_bin, subcmd, "create" if draft_only else "", "--to", recipient, "--subject", subject, "--html-file", html_path]
        cmd = [c for c in cmd if c]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    finally:
        try:
            os.unlink(html_path)
        except OSError:
            pass


def dispatch_email(
    rendered: RenderedEmail,
    payload: Dict[str, Any],
    mode: str = "dry-run",
    recipient: str = DEFAULT_RECIPIENT_EMAIL,
    force: bool = False,
    state_path: Path = POSITIONING_STATE_PATH,
    history_path: Path = ALERT_HISTORY_PATH,
    previews_dir: Path = PREVIEWS_DIR,
) -> Dict[str, Any]:
    """Preview or dispatch a rendered email with state deduplication."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode '{mode}'. Choose from {VALID_MODES}.")

    previews_dir.mkdir(parents=True, exist_ok=True)
    preview_path = previews_dir / f"{rendered.email_type}_{rendered.as_of_date}.html"
    preview_path.write_text(rendered.html, encoding="utf-8")

    history: List[Dict[str, Any]] = load_json_state(history_path, [])
    already_sent = any(h.get("fingerprint") == rendered.fingerprint and h.get("status") == "SENT" for h in history)

    status = "PREVIEW_ONLY"
    if not rendered.should_send and not force:
        status = "SKIPPED_NO_TRIGGER"
    elif already_sent and not force and mode != "dry-run":
        status = "SKIPPED_DUPLICATE"
    elif mode == "dry-run":
        status = "DRY_RUN_SAVED"
    elif mode == "smtp":
        _send_via_smtp(recipient=recipient, subject=rendered.subject, html=rendered.html)
        status = "SENT"
    elif mode == "send":
        _send_via_gmail_cli(recipient=recipient, subject=rendered.subject, html=rendered.html, draft_only=False)
        status = "SENT"
    elif mode == "draft":
        _send_via_gmail_cli(recipient=recipient, subject=rendered.subject, html=rendered.html, draft_only=True)
        status = "DRAFT_CREATED"

    record = {
        "timestamp_hkt": _now_hkt_str(),
        "as_of_date": rendered.as_of_date,
        "email_type": rendered.email_type,
        "mode": mode,
        "status": status,
        "subject": rendered.subject,
        "headline": rendered.headline,
        "trigger_count": len(rendered.triggers),
        "fingerprint": rendered.fingerprint,
        "preview_file": preview_path.name,
    }

    if mode != "dry-run" or not history_path.exists():
        history.insert(0, record)
        save_json_state(history_path, history[:MAX_ALERT_HISTORY_ENTRIES])
        save_json_state(state_path, _snapshot_state(payload))

    return record
