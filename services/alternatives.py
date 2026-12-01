"""Healthy food alternative lookup with category-based fallback."""

import json
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from services.nutrition_lookup import filter_foods_by_preferences, get_food_macros

DEFAULT_ALTS_PATH = Path(__file__).resolve().parent.parent / "data" / "food_alternatives.json"


def load_alternatives_map(json_path: Path = DEFAULT_ALTS_PATH) -> Dict[str, List[Dict[str, str]]]:
    """Load explicit food alternatives mapping from JSON."""
    with open(json_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _build_swap_entry(
    original_macros: Dict[str, object],
    alt_macros: Dict[str, object],
    reason: str,
) -> Dict[str, object]:
    """Build a swap comparison record between original and alternative foods."""
    return {
        "food": alt_macros["food"],
        "display_name": alt_macros["display_name"],
        "serving_g": alt_macros["portion_g"],
        "calories": alt_macros["calories"],
        "protein_g": alt_macros["protein_g"],
        "carbs_g": alt_macros["carbs_g"],
        "fat_g": alt_macros["fat_g"],
        "is_veg": alt_macros["is_veg"],
        "reason": reason,
        "cal_diff": round(float(alt_macros["calories"]) - float(original_macros["calories"]), 1),
        "protein_diff": round(float(alt_macros["protein_g"]) - float(original_macros["protein_g"]), 1),
        "carbs_diff": round(float(alt_macros["carbs_g"]) - float(original_macros["carbs_g"]), 1),
        "fat_diff": round(float(alt_macros["fat_g"]) - float(original_macros["fat_g"]), 1),
    }


def get_healthy_alternatives(
    food_name: str,
    df: pd.DataFrame,
    alts_map: Dict[str, List[Dict[str, str]]],
    portion_g: Optional[float] = None,
    veg_only: bool = False,
    diet_pref: str = "Non-Vegetarian",
    lactose_intolerant: bool = False,
    allergies: Optional[List[str]] = None,
    custom_exclude: str = "",
    max_results: int = 3,
) -> List[Dict[str, object]]:
    """Return healthier alternatives with macro differences vs the selected food."""
    original_macros = get_food_macros(df, food_name, portion_g=portion_g)
    if original_macros is None:
        return []

    effective_diet = "Vegetarian" if (veg_only and diet_pref == "Non-Vegetarian") else diet_pref
    allowed_df = filter_foods_by_preferences(
        df,
        diet_pref=effective_diet,
        lactose_intolerant=lactose_intolerant,
        allergies=allergies,
        custom_exclude=custom_exclude,
    )
    allowed_foods = set(allowed_df["food"].tolist())

    results: List[Dict[str, object]] = []
    seen = {original_macros["food"]}

    # 1. Explicit curated swaps
    for item in alts_map.get(str(original_macros["food"]), []):
        alt_name = item["alternative"]
        if alt_name in seen or alt_name not in allowed_foods:
            continue
        alt_macros = get_food_macros(df, alt_name)
        if alt_macros is None:
            continue
        seen.add(alt_name)
        results.append(_build_swap_entry(original_macros, alt_macros, item["reason"]))
        if len(results) >= max_results:
            return results

    # 2. Fallback: same-category foods with fewer calories per default serving
    category = original_macros["category"]
    orig_cal = float(original_macros["calories"])
    candidates = allowed_df[allowed_df["category"] == category]

    fallback_rows = []
    for _, row in candidates.iterrows():
        cand_food = str(row["food"])
        if cand_food in seen:
            continue
        cand_macros = get_food_macros(df, cand_food)
        if cand_macros is None:
            continue
        if float(cand_macros["calories"]) < orig_cal:
            fallback_rows.append(cand_macros)

    fallback_rows.sort(key=lambda x: float(x["calories"]))
    for cand_macros in fallback_rows:
        seen.add(str(cand_macros["food"]))
        results.append(
            _build_swap_entry(
                original_macros,
                cand_macros,
                f"Lower-calorie option in the same category ({category}).",
            )
        )
        if len(results) >= max_results:
            break

    return results
