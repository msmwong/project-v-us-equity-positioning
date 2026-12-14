"""Build the self-contained interactive US Equity Positioning HTML dashboard."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from equity_positioning.config import (
    ALERT_HISTORY_PATH,
    DASHBOARD_HTML_PATH,
    DASHBOARD_PAYLOAD_PATH,
    TEMPLATES_DIR,
)

TEMPLATE_PATH = TEMPLATES_DIR / "dashboard.html"
DATA_PLACEHOLDER = "__POSITIONING_DASHBOARD_DATA_JSON__"


def _sanitize_json_values(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json_values(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_values(v) for v in obj]
    return obj


def _load_alert_history(path: Optional[Path]) -> List[Dict[str, Any]]:
    if path is None or not path.exists():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return [item for item in raw if isinstance(item, dict)] if isinstance(raw, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def _serialize_for_inline_script(data: Dict[str, Any]) -> str:
    clean = _sanitize_json_values(data)
    dumped = json.dumps(clean, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return dumped.replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def build_dashboard(
    payload_path: Union[str, Path] = DASHBOARD_PAYLOAD_PATH,
    output_path: Union[str, Path] = DASHBOARD_HTML_PATH,
    alert_history_path: Optional[Union[str, Path]] = ALERT_HISTORY_PATH,
    template_path: Union[str, Path] = TEMPLATE_PATH,
) -> Path:
    """Inject dashboard_payload.json into dashboard.html and emit both us_equity_positioning_dashboard.html and index.html."""
    payload_file = Path(payload_path)
    out_file = Path(output_path)
    tpl_file = Path(template_path)
    hist_file = Path(alert_history_path) if alert_history_path is not None else None

    if not payload_file.exists():
        raise FileNotFoundError(f"Dashboard payload not found: {payload_file}")
    if not tpl_file.exists():
        raise FileNotFoundError(f"Dashboard template not found: {tpl_file}")

    payload: Dict[str, Any] = json.loads(payload_file.read_text(encoding="utf-8"))
    payload["alert_history"] = _load_alert_history(hist_file)

    template_html = tpl_file.read_text(encoding="utf-8")
    if DATA_PLACEHOLDER not in template_html:
        raise ValueError(f"Template {tpl_file} missing placeholder {DATA_PLACEHOLDER}")

    compact_json = _serialize_for_inline_script(payload)
    rendered = template_html.replace(DATA_PLACEHOLDER, compact_json, 1)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(rendered, encoding="utf-8")
    if out_file.name == "us_equity_positioning_dashboard.html":
        (out_file.parent / "index.html").write_text(rendered, encoding="utf-8")
    return out_file.resolve()
