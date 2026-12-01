# NutriVision — AI-Powered Meal Analyzer & Diet Planner

NutriVision is a Streamlit web application that combines anthropometric health calculations (BMI, Mifflin-St Jeor BMR, TDEE), pretrained Food-101 image classification (`nateraw/food`), portion-scaled macro analysis, healthier meal swap recommendations, and a rule-based 1-day diet planner.

> **Disclaimer:** All nutritional estimates, BMI/BMR/TDEE calculations, and meal plans are for educational and informational purposes only and do **not** constitute medical advice. Nutrition values in `data/nutrition_db.csv` are reasonable approximations and should be verified against IFCT or USDA FoodData Central.

## Project Structure

```
nutrivision/
├── streamlit_app.py
├── requirements.txt
├── README.md
├── data/
│   ├── nutrition_db.csv
│   ├── food_alternatives.json
│   └── meal_templates.json
├── services/
│   ├── __init__.py
│   ├── bmi_calculator.py
│   ├── food_recognition.py
│   ├── nutrition_lookup.py
│   ├── alternatives.py
│   └── diet_planner.py
└── tests/
    └── test_bmi.py
```

## Quick Start

```bash
cd D:\nutrivision
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Running Tests

```bash
pytest tests/test_bmi.py -v
```
