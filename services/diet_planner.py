"""Rule-based 1-day diet plan generator using meal templates."""

import itertools
import json
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from services.nutrition_lookup import (
    filter_foods_by_preferences,
    format_food_name,
    get_food_macros,
)

DEFAULT_TEMPLATES_PATH = Path(__file__).resolve().parent.parent / "data" / "meal_templates.json"
MEAL_SLOTS = ("breakfast", "lunch", "snack", "dinner")


def load_meal_templates(json_path: Path = DEFAULT_TEMPLATES_PATH) -> Dict[str, List[Dict[str, object]]]:
    """Load meal templates JSON."""
    with open(json_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _evaluate_template(template: Dict[str, object], df: pd.DataFrame) -> Dict[str, object]:
    """Compute total macros and formatted item list for a single meal template."""
    totals = {"calories": 0.0, "protein_g": 0.0, "carbs_g": 0.0, "fat_g": 0.0, "fiber_g": 0.0}
    item_labels: List[str] = []

    for entry in template["items"]:
        macros = get_food_macros(df, str(entry["food"]), portion_g=float(entry["serving_g"]))
        if macros is None:
            continue
        totals["calories"] += float(macros["calories"])
        totals["protein_g"] += float(macros["protein_g"])
        totals["carbs_g"] += float(macros["carbs_g"])
        totals["fat_g"] += float(macros["fat_g"])
        totals["fiber_g"] += float(macros["fiber_g"])
        item_labels.append(f"{format_food_name(str(entry['food']))} ({int(entry['serving_g'])}g)")

    return {
        "name": str(template["name"]),
        "is_veg": bool(template["is_veg"]),
        "items_summary": ", ".join(item_labels),
        "calories": round(totals["calories"], 1),
        "protein_g": round(totals["protein_g"], 1),
        "carbs_g": round(totals["carbs_g"], 1),
        "fat_g": round(totals["fat_g"], 1),
        "fiber_g": round(totals["fiber_g"], 1),
    }


def generate_diet_plan(
    target_calories: float,
    target_protein_g: float,
    veg_only: bool,
    df: pd.DataFrame,
    templates: Dict[str, List[Dict[str, object]]],
    diet_pref: str = "Non-Vegetarian",
    lactose_intolerant: bool = False,
    allergies: Optional[List[str]] = None,
    custom_exclude: str = "",
) -> Dict[str, object]:
    """Pick 1 breakfast, lunch, snack, and dinner to match calorie (~10%) and protein targets."""
    effective_diet = "Vegetarian" if (veg_only and diet_pref == "Non-Vegetarian") else diet_pref
    allowed_df = filter_foods_by_preferences(
        df,
        diet_pref=effective_diet,
        lactose_intolerant=lactose_intolerant,
        allergies=allergies,
        custom_exclude=custom_exclude,
    )
    allowed_foods = set(allowed_df["food"].tolist())

    slot_options: Dict[str, List[Dict[str, object]]] = {}
    fallback_slots: List[str] = []
    for slot in MEAL_SLOTS:
        filtered = [
            t
            for t in templates.get(slot, [])
            if all(str(item["food"]).strip().lower() in allowed_foods for item in t.get("items", []))
        ]
        if not filtered:
            fallback_slots.append(slot)
            filtered = [
                t
                for t in templates.get(slot, [])
                if (effective_diet != "Vegetarian" or bool(t.get("is_veg", False)))
            ] or templates.get(slot, [])
        slot_options[slot] = [_evaluate_template(t, df) for t in filtered]

    best_combo = None
    best_score = float("inf")

    for combo in itertools.product(
        slot_options["breakfast"],
        slot_options["lunch"],
        slot_options["snack"],
        slot_options["dinner"],
    ):
        total_cal = sum(float(m["calories"]) for m in combo)
        total_prot = sum(float(m["protein_g"]) for m in combo)

        cal_rel_err = abs(total_cal - target_calories) / max(target_calories, 1.0)
        prot_rel_err = abs(total_prot - target_protein_g) / max(target_protein_g, 1.0)

        # Heavily penalize exceeding 10% calorie tolerance, then optimize protein match.
        tolerance_penalty = 5.0 * max(0.0, cal_rel_err - 0.10)
        score = cal_rel_err + (0.65 * prot_rel_err) + tolerance_penalty

        if score < best_score:
            best_score = score
            best_combo = combo

    meals = []
    totals = {"calories": 0.0, "protein_g": 0.0, "carbs_g": 0.0, "fat_g": 0.0, "fiber_g": 0.0}
    if best_combo is not None:
        for slot, meal in zip(MEAL_SLOTS, best_combo):
            meals.append({"slot": slot.title(), **meal})
            totals["calories"] += float(meal["calories"])
            totals["protein_g"] += float(meal["protein_g"])
            totals["carbs_g"] += float(meal["carbs_g"])
            totals["fat_g"] += float(meal["fat_g"])
            totals["fiber_g"] += float(meal["fiber_g"])

    totals = {k: round(v, 1) for k, v in totals.items()}
    cal_diff_pct = round(abs(totals["calories"] - target_calories) / max(target_calories, 1.0) * 100.0, 1)

    return {
        "meals": meals,
        "totals": totals,
        "calorie_diff_pct": cal_diff_pct,
        "within_10_pct": cal_diff_pct <= 10.0,
        "fallback_slots": fallback_slots,
    }
