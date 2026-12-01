"""Daily water intake and date-based meal consumption tracker."""

import json
from datetime import date
from pathlib import Path
from typing import Dict, List

DEFAULT_LOGS_PATH = Path(__file__).resolve().parent.parent / "data" / "daily_logs.json"


def load_daily_logs(logs_path: Path = DEFAULT_LOGS_PATH) -> Dict[str, Dict[str, object]]:
    """Load persisted daily water and meal logs from JSON."""
    if not logs_path.exists():
        return {}
    try:
        with open(logs_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
            return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def save_daily_logs(logs: Dict[str, Dict[str, object]], logs_path: Path = DEFAULT_LOGS_PATH) -> None:
    """Persist daily water and meal logs to JSON."""
    logs_path.parent.mkdir(parents=True, exist_ok=True)
    with open(logs_path, "w", encoding="utf-8") as fh:
        json.dump(logs, fh, indent=2)


def get_day_log(
    logs: Dict[str, Dict[str, object]],
    selected_date: date,
    default_water_goal_ml: int = 2500,
) -> Dict[str, object]:
    """Retrieve or initialize a log entry for a specific date."""
    key = selected_date.isoformat()
    if key not in logs:
        logs[key] = {
            "water_ml": 0,
            "water_goal_ml": int(default_water_goal_ml),
            "checked_slots": [],
            "logged_meals": [],
        }
    return logs[key]


def render_water_bottle_svg(consumed_ml: float, goal_ml: float) -> str:
    """Return an HTML/SVG illustration of a water bottle filled proportionally."""
    goal = max(float(goal_ml), 1.0)
    ratio = min(max(float(consumed_ml) / goal, 0.0), 1.0)
    pct = round(ratio * 100.0, 1)

    # Bottle body spans y=65 to y=275 (height=210)
    body_top = 65
    body_height = 210
    fill_height = round(body_height * ratio, 1)
    fill_y = round(body_top + (body_height - fill_height), 1)
    remaining_ml = max(0, int(round(goal - consumed_ml)))

    return f"""<div style="display:flex; flex-direction:column; align-items:center; padding:8px 0;">
<svg width="160" height="305" viewBox="0 0 160 305" xmlns="http://www.w3.org/2000/svg">
<defs>
<clipPath id="bottle-clip">
<path d="M58,42 L102,42 L106,62 Q128,72 128,96 L128,266 Q128,284 110,284 L50,284 Q32,284 32,266 L32,96 Q32,72 54,62 Z" />
</clipPath>
<linearGradient id="water-grad" x1="0" y1="0" x2="0" y2="1">
<stop offset="0%" stop-color="#38bdf8" />
<stop offset="100%" stop-color="#0284c7" />
</linearGradient>
</defs>
<rect x="56" y="14" width="48" height="22" rx="6" fill="#0ea5e9" stroke="#0369a1" stroke-width="2.5"/>
<rect x="60" y="34" width="40" height="8" rx="2" fill="#bae6fd" stroke="#0369a1" stroke-width="2"/>
<path d="M58,42 L102,42 L106,62 Q128,72 128,96 L128,266 Q128,284 110,284 L50,284 Q32,284 32,266 L32,96 Q32,72 54,62 Z" fill="#f0f9ff" fill-opacity="0.25" />
<g clip-path="url(#bottle-clip)">
<rect x="30" y="{fill_y}" width="100" height="{fill_height + 20}" fill="url(#water-grad)" />
<ellipse cx="80" cy="{fill_y}" rx="48" ry="5" fill="#7dd3fc" fill-opacity="0.85" />
</g>
<path d="M58,42 L102,42 L106,62 Q128,72 128,96 L128,266 Q128,284 110,284 L50,284 Q32,284 32,266 L32,96 Q32,72 54,62 Z" fill="none" stroke="#38bdf8" stroke-width="3.5" />
<line x1="112" y1="117" x2="124" y2="117" stroke="#94a3b8" stroke-width="2"/>
<line x1="112" y1="170" x2="124" y2="170" stroke="#94a3b8" stroke-width="2"/>
<line x1="112" y1="222" x2="124" y2="222" stroke="#94a3b8" stroke-width="2"/>
<text x="80" y="185" text-anchor="middle" font-family="sans-serif" font-size="22" font-weight="bold" fill="{'#ffffff' if ratio >= 0.48 else '#0284c7'}">{pct:.0f}%</text>
</svg>
<div style="font-size:14px; color:#94a3b8; margin-top:4px;"><strong>{int(consumed_ml)} ml</strong> consumed &bull; <strong>{remaining_ml} ml</strong> left</div>
</div>"""


def summarize_consumed_nutrition(
    plan_meals: List[Dict[str, object]],
    checked_slots: List[str],
    logged_meals: List[Dict[str, object]],
) -> Dict[str, float]:
    """Sum calories and macros for all checked plan meals and consumed logged meals."""
    totals = {"calories": 0.0, "protein_g": 0.0, "carbs_g": 0.0, "fat_g": 0.0}
    checked_set = set(checked_slots)

    for meal in plan_meals:
        if meal.get("slot") in checked_set:
            totals["calories"] += float(meal.get("calories", 0.0))
            totals["protein_g"] += float(meal.get("protein_g", 0.0))
            totals["carbs_g"] += float(meal.get("carbs_g", 0.0))
            totals["fat_g"] += float(meal.get("fat_g", 0.0))

    for item in logged_meals:
        if item.get("consumed", True):
            totals["calories"] += float(item.get("calories", 0.0))
            totals["protein_g"] += float(item.get("protein_g", 0.0))
            totals["carbs_g"] += float(item.get("carbs_g", 0.0))
            totals["fat_g"] += float(item.get("fat_g", 0.0))

    return {k: round(v, 1) for k, v in totals.items()}
