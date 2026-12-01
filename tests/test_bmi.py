"""Unit tests for BMI, BMR, TDEE, and daily target calculations."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from services.bmi_calculator import (
    calculate_bmi,
    calculate_bmr,
    calculate_daily_targets,
    calculate_tdee,
    feet_inches_to_cm,
    get_bmi_category,
    lbs_to_kg,
)


def test_unit_conversions():
    assert feet_inches_to_cm(5, 7) == 170.18
    assert lbs_to_kg(154.32) == 70.0
    with pytest.raises(ValueError):
        feet_inches_to_cm(0, 0)
    with pytest.raises(ValueError):
        lbs_to_kg(0)


def test_calculate_bmi_and_categories():
    bmi = calculate_bmi(weight_kg=70, height_cm=175)
    assert bmi == 22.9
    assert get_bmi_category(17.0) == "Underweight"
    assert get_bmi_category(22.9) == "Normal weight"
    assert get_bmi_category(27.5) == "Overweight"
    assert get_bmi_category(32.0) == "Obese"


def test_invalid_height_or_weight_raises():
    with pytest.raises(ValueError):
        calculate_bmi(weight_kg=0, height_cm=170)
    with pytest.raises(ValueError):
        calculate_bmi(weight_kg=70, height_cm=-10)
    with pytest.raises(ValueError):
        calculate_bmr(weight_kg=70, height_cm=170, age=0, gender="Male")


def test_mifflin_st_jeor_bmr_and_tdee():
    male_bmr = calculate_bmr(weight_kg=70, height_cm=175, age=25, gender="Male")
    female_bmr = calculate_bmr(weight_kg=60, height_cm=165, age=25, gender="Female")
    assert male_bmr == 1673.8
    assert female_bmr == 1345.2

    tdee = calculate_tdee(male_bmr, "Moderately active (3-5 days/week)")
    assert tdee == round(1673.8 * 1.55, 1)


def test_daily_targets_goals_and_underage_flag():
    lose = calculate_daily_targets(
        weight_kg=80,
        height_cm=175,
        age=26,
        gender="Male",
        activity_level="Lightly active (1-3 days/week)",
        goal="Lose Weight",
    )
    maintain = calculate_daily_targets(
        weight_kg=80,
        height_cm=175,
        age=26,
        gender="Male",
        activity_level="Lightly active (1-3 days/week)",
        goal="Maintain Weight",
    )
    gain = calculate_daily_targets(
        weight_kg=80,
        height_cm=175,
        age=26,
        gender="Male",
        activity_level="Lightly active (1-3 days/week)",
        goal="Gain Weight",
    )
    assert lose["target_calories"] < maintain["target_calories"] < gain["target_calories"]
    assert lose["is_underage"] is False

    minor = calculate_daily_targets(
        weight_kg=55,
        height_cm=165,
        age=15,
        gender="Female",
        activity_level="Sedentary (little/no exercise)",
        goal="Maintain Weight",
    )
    assert minor["is_underage"] is True
