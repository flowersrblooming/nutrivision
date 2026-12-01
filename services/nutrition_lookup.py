"""Nutrition database loading and portion-scaled macro lookup."""

from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd


DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "nutrition_db.csv"


def load_nutrition_db(csv_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Load the nutrition CSV into a DataFrame."""
    df = pd.read_csv(csv_path)
    df["food"] = df["food"].astype(str).str.strip().str.lower()
    df["is_veg"] = df["is_veg"].astype(str).str.lower().isin(["true", "1", "yes"])
    if "is_vegan" in df.columns:
        df["is_vegan"] = df["is_vegan"].astype(str).str.lower().isin(["true", "1", "yes"])
    else:
        df["is_vegan"] = df["is_veg"]
    if "cuisine" not in df.columns:
        df["cuisine"] = "General"
    if "allergens" not in df.columns:
        df["allergens"] = "none"
    df["allergens"] = df["allergens"].fillna("none").astype(str).str.lower()
    return df


def row_matches_preferences(
    row: pd.Series,
    diet_pref: str = "Non-Vegetarian",
    lactose_intolerant: bool = False,
    allergies: Optional[List[str]] = None,
    custom_exclude: str = "",
) -> bool:
    """Return True if a food row satisfies diet, lactose, allergy, and custom filters."""
    if diet_pref == "Vegetarian" and not bool(row["is_veg"]):
        return False
    if diet_pref == "Vegan" and not (bool(row["is_veg"]) and bool(row["is_vegan"])):
        return False

    row_allergens = {a.strip() for a in str(row.get("allergens", "none")).split("|") if a.strip() and a.strip() != "none"}
    if lactose_intolerant and "dairy" in row_allergens:
        return False

    if allergies:
        selected = {a.strip().lower() for a in allergies if a.strip()}
        if row_allergens & selected:
            return False

    if custom_exclude.strip():
        terms = [t.strip().lower().replace(" ", "_") for t in custom_exclude.split(",") if t.strip()]
        food_text = f"{row['food']} {row['category']} {row.get('cuisine', '')} {row.get('allergens', '')}".lower()
        if any(term in food_text for term in terms):
            return False

    return True


def filter_foods_by_preferences(
    df: pd.DataFrame,
    diet_pref: str = "Non-Vegetarian",
    lactose_intolerant: bool = False,
    allergies: Optional[List[str]] = None,
    custom_exclude: str = "",
) -> pd.DataFrame:
    """Filter nutrition DataFrame by dietary preferences and allergies."""
    mask = df.apply(
        lambda r: row_matches_preferences(
            r,
            diet_pref=diet_pref,
            lactose_intolerant=lactose_intolerant,
            allergies=allergies,
            custom_exclude=custom_exclude,
        ),
        axis=1,
    )
    return df[mask]


def format_food_name(food_key: str) -> str:
    """Convert snake_case food identifier to Title Case."""
    return food_key.replace("_", " ").strip().title()


def get_all_foods(df: pd.DataFrame) -> List[str]:
    """Return sorted list of food identifiers from the nutrition database."""
    return sorted(df["food"].tolist())


def get_cuisines(df: pd.DataFrame) -> List[str]:
    """Return sorted unique cuisines from the nutrition database."""
    return sorted(df["cuisine"].dropna().astype(str).unique().tolist())


def get_categories(df: pd.DataFrame) -> List[str]:
    """Return sorted unique categories from the nutrition database."""
    return sorted(df["category"].dropna().astype(str).unique().tolist())


def search_foods(
    df: pd.DataFrame,
    query: str = "",
    cuisine: str = "All",
    category: str = "All",
) -> List[str]:
    """Filter foods by search query, cuisine, and category."""
    subset = df
    if cuisine and cuisine != "All":
        subset = subset[subset["cuisine"] == cuisine]
    if category and category != "All":
        subset = subset[subset["category"] == category]
    if query.strip():
        q = query.strip().lower().replace(" ", "_")
        q_plain = query.strip().lower()
        mask = (
            subset["food"].str.contains(q, na=False)
            | subset["food"].str.replace("_", " ").str.contains(q_plain, na=False)
            | subset["cuisine"].astype(str).str.lower().str.contains(q_plain, na=False)
            | subset["category"].astype(str).str.lower().str.contains(q_plain, na=False)
        )
        subset = subset[mask]
    return sorted(subset["food"].tolist())


def get_food_macros(
    df: pd.DataFrame,
    food_name: str,
    portion_g: Optional[float] = None,
) -> Optional[Dict[str, object]]:
    """Return nutrition breakdown for a food scaled to portion_g (or default serving)."""
    normalized = food_name.strip().lower().replace(" ", "_")
    matches = df[df["food"] == normalized]
    if matches.empty:
        return None

    row = matches.iloc[0]
    default_serving = float(row["default_serving_g"])
    serving = float(portion_g) if portion_g is not None else default_serving
    scale = serving / 100.0

    return {
        "food": str(row["food"]),
        "display_name": format_food_name(str(row["food"])),
        "portion_g": round(serving, 1),
        "default_serving_g": round(default_serving, 1),
        "calories": round(float(row["calories"]) * scale, 1),
        "protein_g": round(float(row["protein_g"]) * scale, 1),
        "carbs_g": round(float(row["carbs_g"]) * scale, 1),
        "fat_g": round(float(row["fat_g"]) * scale, 1),
        "fiber_g": round(float(row["fiber_g"]) * scale, 1),
        "category": str(row["category"]),
        "cuisine": str(row.get("cuisine", "General")),
        "is_veg": bool(row["is_veg"]),
        "is_vegan": bool(row.get("is_vegan", row["is_veg"])),
        "allergens": str(row.get("allergens", "none")),
    }
