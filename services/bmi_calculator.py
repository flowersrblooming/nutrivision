"""BMI, BMR (Mifflin-St Jeor), TDEE, and daily macro target calculations."""

from typing import Dict

ACTIVITY_MULTIPLIERS: Dict[str, float] = {
    "Sedentary (little/no exercise)": 1.2,
    "Lightly active (1-3 days/week)": 1.375,
    "Moderately active (3-5 days/week)": 1.55,
    "Very active (6-7 days/week)": 1.725,
    "Extra active (very hard exercise/physical job)": 1.9,
}

GOAL_CALORIE_ADJUSTMENTS: Dict[str, int] = {
    "Lose Weight": -500,
    "Maintain Weight": 0,
    "Gain Weight": 350,
}

GOAL_MACRO_RATIOS: Dict[str, Dict[str, float]] = {
    "Lose Weight": {"protein": 0.30, "carbs": 0.40, "fat": 0.30},
    "Maintain Weight": {"protein": 0.25, "carbs": 0.50, "fat": 0.25},
    "Gain Weight": {"protein": 0.28, "carbs": 0.47, "fat": 0.25},
}


def feet_inches_to_cm(feet: float, inches: float = 0.0) -> float:
    """Convert height from feet and inches to centimeters."""
    if feet < 0 or inches < 0:
        raise ValueError("Feet and inches cannot be negative.")
    total_inches = (feet * 12.0) + inches
    if total_inches <= 0:
        raise ValueError("Height must be greater than 0.")
    return round(total_inches * 2.54, 2)


def lbs_to_kg(weight_lbs: float) -> float:
    """Convert weight from pounds to kilograms."""
    if weight_lbs <= 0:
        raise ValueError("Weight must be greater than 0 lbs.")
    return round(weight_lbs * 0.45359237, 2)


def calculate_bmi(weight_kg: float, height_cm: float) -> float:
    """Calculate Body Mass Index (kg/m^2)."""
    if weight_kg <= 0:
        raise ValueError("Weight must be greater than 0 kg.")
    if height_cm <= 0:
        raise ValueError("Height must be greater than 0 cm.")
    height_m = height_cm / 100.0
    return round(weight_kg / (height_m ** 2), 1)


def get_bmi_category(bmi: float) -> str:
    """Return standard WHO adult BMI category."""
    if bmi < 18.5:
        return "Underweight"
    if bmi < 25.0:
        return "Normal weight"
    if bmi < 30.0:
        return "Overweight"
    return "Obese"


def calculate_bmr(weight_kg: float, height_cm: float, age: int, gender: str) -> float:
    """Calculate Basal Metabolic Rate using the Mifflin-St Jeor equation."""
    if weight_kg <= 0:
        raise ValueError("Weight must be greater than 0 kg.")
    if height_cm <= 0:
        raise ValueError("Height must be greater than 0 cm.")
    if age <= 0:
        raise ValueError("Age must be greater than 0 years.")

    normalized_gender = gender.strip().lower()
    base = (10.0 * weight_kg) + (6.25 * height_cm) - (5.0 * age)
    if normalized_gender == "male":
        return round(base + 5.0, 1)
    if normalized_gender == "female":
        return round(base - 161.0, 1)
    raise ValueError("Gender must be 'Male' or 'Female'.")


def calculate_tdee(bmr: float, activity_level: str) -> float:
    """Calculate Total Daily Energy Expenditure from BMR and activity level."""
    if activity_level not in ACTIVITY_MULTIPLIERS:
        raise ValueError(f"Unknown activity level: {activity_level}")
    return round(bmr * ACTIVITY_MULTIPLIERS[activity_level], 1)


def calculate_daily_targets(
    weight_kg: float,
    height_cm: float,
    age: int,
    gender: str,
    activity_level: str,
    goal: str,
) -> Dict[str, object]:
    """Compute BMI, BMR, TDEE, and daily calorie/macro targets."""
    if goal not in GOAL_CALORIE_ADJUSTMENTS:
        raise ValueError(f"Unknown goal: {goal}")

    bmi = calculate_bmi(weight_kg, height_cm)
    bmi_category = get_bmi_category(bmi)
    bmr = calculate_bmr(weight_kg, height_cm, age, gender)
    tdee = calculate_tdee(bmr, activity_level)

    raw_target = tdee + GOAL_CALORIE_ADJUSTMENTS[goal]
    target_calories = round(max(1200.0, raw_target), 0)

    ratios = GOAL_MACRO_RATIOS[goal]
    protein_g = round((target_calories * ratios["protein"]) / 4.0, 1)
    carbs_g = round((target_calories * ratios["carbs"]) / 4.0, 1)
    fat_g = round((target_calories * ratios["fat"]) / 9.0, 1)

    return {
        "bmi": bmi,
        "bmi_category": bmi_category,
        "bmr": bmr,
        "tdee": tdee,
        "target_calories": target_calories,
        "protein_g": protein_g,
        "carbs_g": carbs_g,
        "fat_g": fat_g,
        "is_underage": age < 18,
    }
