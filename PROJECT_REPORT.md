# NutriVision: AI-Powered Meal Analyzer, Personalized Diet & Hydration Planner

**Project Report**  
**Platform:** Python 3.10+ · Streamlit · Hugging Face Transformers (CPU) · Plotly  
**Repository Location:** `D:\nutrivision`

---

![NutriVision System Overview](C:/Users/ABHAY KUMAR SINGH/.gemini/antigravity/brain/9a292e12-1f12-4ea3-8878-cc224eeebe30/nutrivision_overview_v2_1796154975766.jpg)

---

## 1. Abstract

**NutriVision** is an interactive, AI-assisted nutrition, meal-analysis, and hydration-tracking web application built using Python and Streamlit. It integrates anthropometric energy-expenditure modeling—Body Mass Index (BMI), Mifflin-St Jeor Basal Metabolic Rate (BMR), and Total Daily Energy Expenditure (TDEE) with metric (`cm`, `kg`) and imperial (`ft/in`, `lbs`) unit support—with a pretrained Zero-Shot CLIP Vision-Language model (`openai/clip-vit-base-patch32`) running on CPU without custom model training. By scoring both single-dish images and overlapping $3\times 3$ plate-region crops against a curated 100-item multi-cuisine nutrition database (64 Indian/Indo-Chinese and 36 global dishes), NutriVision identifies multiple items from a single meal photo, scales macronutrients (`calories`, `protein`, `carbs`, `fat`, `fiber`) across adjustable portions (`25–600 g`), and compares intake against personalized daily targets. The system further provides healthier meal swap recommendations, a rule-based 1-day diet planner respecting Vegetarian, Non-Vegetarian, Vegan, Lactose-Intolerant, Allergy, and Custom preferences, and a date-based meal checklist paired with a graphical SVG water-bottle hydration tracker. All outputs are explicitly labeled as informational estimates rather than medical advice.

---

## 2. Introduction

### 2.1 Background & Motivation
Maintaining balanced daily nutrition is challenging when users must manually search calorie tables, estimate portion weights, and account for regional cuisines—particularly complex Indian meals such as *thalis*, curries, lentils, and flatbreads. Existing consumer nutrition apps often rely on tedious manual logging or Western-centric food classifiers (such as Food-101) that fail to recognize regional Indian dishes or multi-item plates.

### 2.2 Problem Statement
Design and implement a lightweight, CPU-only, first-try-runnable web application that:
1. Computes personalized daily calorie and macronutrient targets from user anthropometrics (supporting `cm`/`ft & in` and `kg`/`lbs`).
2. Identifies single dishes and multi-item plates (2–8 items per photo) across Indian and global cuisines without requiring model training.
3. Recommends lower-calorie or higher-protein food swaps and generates a 1-day meal plan tailored to dietary, lactose, allergy, and custom restrictions.
4. Tracks daily water consumption graphically and logs consumed meals by calendar date.

### 2.3 Scope & Disclaimer
> [!IMPORTANT]
> NutriVision is an educational and informational prototype. Nutritional values in `data/nutrition_db.csv` are reasonable approximations and should be verified against standardized references such as **IFCT** (Indian Food Composition Tables) or **USDA FoodData Central**. All BMI, BMR, TDEE, and meal recommendations are **estimates only** and do not constitute medical advice.

---

## 3. System Architecture

NutriVision follows a modular, layered architecture separating the **Presentation Layer** (`streamlit_app.py`), **Domain Services Layer** (`services/*.py`), **AI Inference Layer** (`CLIPModel` + `CLIPProcessor` cached on CPU), and **Data & Persistence Layer** (`data/*.csv`, `data/*.json`).

```mermaid
flowchart TD
    UI["Streamlit Web UI (5 Tabs + Sidebar)"] --> BMI["services/bmi_calculator.py<br/>BMI, Mifflin-St Jeor BMR, TDEE, Unit Conversions"]
    UI --> FR["services/food_recognition.py<br/>Zero-Shot CLIP (3x3 Plate Grid + Full View)"]
    UI --> NL["services/nutrition_lookup.py<br/>100-Food Search, Portion Scaling, Allergy/Diet Filters"]
    UI --> ALT["services/alternatives.py<br/>Curated Swaps + Category Fallback"]
    UI --> DP["services/diet_planner.py<br/>Rule-Based 1-Day Meal Optimizer"]
    UI --> DT["services/daily_tracker.py<br/>SVG Water Bottle + Date-Based Meal Checklist"]

    FR --> NL
    ALT --> NL
    DP --> NL

    NL --> CSV[("data/nutrition_db.csv<br/>100 Foods, 18 Cuisines")]
    ALT --> ALTS[("data/food_alternatives.json<br/>32 Curated Swap Maps")]
    DP --> TMPL[("data/meal_templates.json<br/>Veg & Non-Veg Templates")]
    DT --> LOGS[("data/daily_logs.json<br/>Per-Date Water & Meal Logs")]
```

### 3.1 Directory Structure
```text
D:\nutrivision\
├── streamlit_app.py              # 5-tab Streamlit UI, custom CSS, state management
├── requirements.txt              # Python dependencies
├── README.md                     # Quick-start and test instructions
├── data/
│   ├── nutrition_db.csv          # 100 Indian & global foods with cuisine, vegan, allergen tags
│   ├── food_alternatives.json    # Curated healthier swap mappings
│   ├── meal_templates.json       # Breakfast, lunch, snack, dinner templates
│   └── daily_logs.json           # Persisted daily water and meal checklist logs
├── services/
│   ├── __init__.py
│   ├── bmi_calculator.py         # Anthropometric & macro target formulas
│   ├── food_recognition.py       # Cached CPU CLIP zero-shot & 3x3 plate detector
│   ├── nutrition_lookup.py       # CSV loader, search, preference filter, portion scaler
│   ├── alternatives.py           # Swap recommender with category fallback
│   ├── diet_planner.py           # Combinatorial 1-day meal plan generator
│   └── daily_tracker.py          # SVG water bottle renderer & daily consumption summary
└── tests/
    └── test_bmi.py               # Automated pytest suite
```

---

## 4. Technology Stack

| Layer | Technology / Library | Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.10+ (verified on 3.14.4) | Core application logic and data processing |
| **Web Framework** | Streamlit (`>=1.32.0`) | Interactive 5-tab dashboard, sidebar controls, `@st.cache_resource` / `@st.cache_data` |
| **AI / Vision** | Hugging Face `transformers` + `torch` (CPU) | Pretrained `openai/clip-vit-base-patch32` zero-shot image classification |
| **Data Processing** | `pandas`, `json`, `csv` | Nutrition database querying, filtering, and template evaluation |
| **Image Processing** | `Pillow` (`PIL`) | RGB conversion and $3\times 3$ overlapping region cropping |
| **Visualization** | `plotly` + custom HTML/SVG | Macronutrient pie chart, progress bars, and dynamic SVG water bottle |
| **Testing** | `pytest` | Automated unit tests for anthropometric and unit-conversion logic |

---

## 5. Detailed Implementation

### 5.1 Anthropometric & Daily Target Engine (`services/bmi_calculator.py`)
- **Unit Conversions:** `feet_inches_to_cm(feet, inches)` and `lbs_to_kg(weight_lbs)` allow seamless switching between metric and imperial inputs.
- **BMI & WHO Categories:**
  $$\text{BMI} = \frac{\text{weight}_{\text{kg}}}{(\text{height}_{\text{cm}} / 100)^2}$$
  Classified into *Underweight* ($<18.5$), *Normal weight* ($18.5\text{--}24.9$), *Overweight* ($25.0\text{--}29.9$), and *Obese* ($\ge 30.0$).
- **BMR (Mifflin-St Jeor Equation):**
  $$\text{BMR}_{\text{male}} = 10W + 6.25H - 5A + 5, \quad \text{BMR}_{\text{female}} = 10W + 6.25H - 5A - 161$$
- **TDEE & Goal Targets:** Multiplies BMR by activity factors (`1.2` to `1.9`), applies goal calorie adjustments (`-500` Lose, `0` Maintain, `+350` Gain with a `1200 kcal` safety floor), and computes protein, carb, and fat targets in grams.
- **Edge Cases:** Raises `ValueError` for non-positive height/weight/age and flags `is_underage` when `age < 18` to display an adolescent formula disclaimer.

### 5.2 Multi-Cuisine Dataset & Dietary Filtering (`services/nutrition_lookup.py`)
- **Dataset (`data/nutrition_db.csv`):** 100 foods across 18 cuisines—including **64 Indian & Indo-Chinese dishes** (North Indian, South Indian, West Indian, East Indian, Indian Street Food, Indo-Chinese) and **36 global dishes** (American, Italian, Mexican, Japanese, Thai, Mediterranean, Middle Eastern, Korean, Asian, Continental).
- **Schema:** `food, calories, protein_g, carbs_g, fat_g, fiber_g` (per 100g), `default_serving_g`, `category`, `is_veg`, `cuisine`, `is_vegan`, `allergens`.
- **Search & Preference Filtering:** `search_foods()` filters by substring query, cuisine, and food category. `row_matches_preferences()` enforces `Vegetarian`, `Vegan` (requiring both `is_veg` and `is_vegan`), `Lactose Intolerant` (excluding `dairy`), multi-select `allergies`, and comma-separated `custom_exclude` keywords.

### 5.3 Zero-Shot CLIP & Multi-Item Plate Recognition (`services/food_recognition.py`)

Initially, `nateraw/food` (Food-101) was limited to 101 Western single-dish classes. To support Indian dishes and multi-item plates without training a new model, NutriVision uses **`openai/clip-vit-base-patch32`** with cached text embeddings:

```mermaid
flowchart LR
    Img["Uploaded Plate Photo"] --> Crops["Extract 10 Regions<br/>(Full Plate + Overlapping 3x3 Grid)"]
    CSV["100 CSV Food Names"] --> Prompts["Encode Text Prompts Once<br/>(@st.cache_resource)"]
    Crops --> VisEnc["CLIP Image Encoder (CPU Batch)"]
    Prompts --> Sim["Cosine Similarity & Softmax"]
    VisEnc --> Sim
    Sim --> Agg["Aggregate Top-2 per Region<br/>Deduplicate & Rank Top 8"]
    Agg --> Plate["Populate Interactive Plate Builder<br/>(25-600g Sliders + Add/Remove)"]
```

- **Performance Optimization:** `_get_cached_text_features()` encodes all 100 food prompts once and caches the normalized tensor, allowing all 10 image crops to be scored in a single batched matrix multiplication on CPU (~5.44 s).

### 5.4 Healthy Alternatives (`services/alternatives.py`)
- Looks up curated swaps in `data/food_alternatives.json` (32 mapped dishes) and filters candidates against the user's active dietary, lactose, allergy, and custom exclusion rules.
- Falls back to same-category foods with fewer calories per default serving when no explicit swap exists, displaying exact `cal_diff`, `protein_diff`, `carbs_diff`, and `fat_diff` deltas.

### 5.5 Rule-Based 1-Day Diet Planner (`services/diet_planner.py`)

```mermaid
flowchart TD
    Prefs["User Diet, Lactose, Allergies & Custom Exclusions"] --> Filter["Filter Meal Templates<br/>(Breakfast, Lunch, Snack, Dinner)"]
    Filter --> Combos["Evaluate Slot Combinations<br/>(itertools.product)"]
    Combos --> Score["Minimize Calorie Error (10% Tolerance Penalty)<br/>+ 0.65 x Protein Error"]
    Score --> Output["Return Best 4-Meal Plan + Daily Totals"]
```

### 5.6 Graphical Water Tracker & Date-Based Meal Checklist (`services/daily_tracker.py`)
- **SVG Water Bottle:** `render_water_bottle_svg()` dynamically computes fill height from `consumed_ml / water_goal_ml` and renders a vector bottle with cap, measurement ticks, percentage label, and quick-add buttons (`+250 ml`, `+500 ml`, `+1000 ml`, `−250 ml`, `Reset`).
- **Date-Based Meal Checklist:** Users pick any calendar date, check off planned meals (`Breakfast`, `Lunch`, `Snack`, `Dinner`) or logged/analyzed meals (crossed out with `~~strikethrough~~`), and track consumed calories and macros persisted in `data/daily_logs.json`.

---

## 6. Testing and Validation

All core logic, data integrity, inference pipelines, and server startup were verified in the WSL2 Ubuntu environment (`~/nutrivision_venv`):

| Test / Check | Scope | Observed Result |
| :--- | :--- | :--- |
| **`pytest tests/test_bmi.py -v`** | 5 unit tests (`test_unit_conversions`, `test_calculate_bmi_and_categories`, `test_invalid_height_or_weight_raises`, `test_mifflin_st_jeor_bmr_and_tdee`, `test_daily_targets_goals_and_underage_flag`) | **5 passed in 0.09s** |
| **Dataset Integrity Check** | `data/nutrition_db.csv`, `food_alternatives.json`, `meal_templates.json` | **100 foods**, **18 cuisines**, **0 missing references** |
| **Dietary & Allergy Filtering** | `Vegan + Lactose-Free + Nut-Free` plan & alternatives | **42 vegan foods**, strict compliant 4-meal plan (`fallback: []`) |
| **Search & Category Filtering** | `search_foods()` on `paneer`, `South Indian`, `Fast Food` | **7 paneer dishes**, **13 South Indian**, **12 Fast Food** |
| **CLIP Multi-Item Inference** | Real Indian thali image (`predict_plate_items`, 10 regions) | **8 items detected in 5.44s** (`error: None`) |
| **Daily Tracker & SVG Check** | `get_day_log`, `render_water_bottle_svg`, `summarize_consumed_nutrition` | **Passed** (`50%` SVG fill, `612.0 kcal` sum) |
| **Streamlit Server Smoke Test** | `streamlit run streamlit_app.py --server.headless true` | **HTTP 200 OK** on `http://localhost:8501` |

---

## 7. Results and Evaluation

### 7.1 Multi-Item Indian Thali Case Study
When evaluating a multi-dish Indian *thali* image containing curries, yellow *dal*, *raita*, *roti*, and steamed rice:

![Indian Thali Multi-Item Detection Case Study](C:/Users/ABHAY KUMAR SINGH/.gemini/antigravity/brain/9a292e12-1f12-4ea3-8878-cc224eeebe30/thali_detection_example.jpg)

- **Before (Single-Label Food-101 / Single-Dish Mode):** Returned only top-3 overall guesses (`Dal Tadka`, `Baingan Bharta`, `Sambar`), missing the rice, flatbread, and side curries.
- **After (Zero-Shot CLIP + 3×3 Plate Grid):** Completed inference in **5.44 s** on CPU and surfaced regional detections across the plate (`Sambar` in `Mid-Center`, `Dal Tadka` and `Dal Makhani` in `Top-Center`, `Jeera Rice` in `Bottom-Center`, `Besan Chilla` in `Bottom-Left`, and `Chole Bhature` in `Top-Right`). Users can confirm, remove, or add any of the 100 dishes via the search box and adjust individual portion sliders (`25–600 g`).

### 7.2 Strengths & Trade-Offs
- **Strengths:** Zero training required, runs reliably on CPU, handles Indian and global cuisines, enforces strict vegan/lactose/allergy rules, and provides an end-to-end daily tracking workflow.
- **Trade-Offs:** Fixed $3\times 3$ grid crops can still overlap multiple small bowls in dense *thalis*, and visually similar curries or flatbreads (e.g., *roti* vs. *besan chilla*) occasionally require one-click manual confirmation from the searchable dropdown.

---

## 8. Future Scope

1. **Automated Portion Volume Estimation:** Replace manual gram sliders with monocular depth estimation and plate-reference scaling to estimate serving weights directly from 2D photos.
2. **Open-Vocabulary Object Detection / Segmentation:** Integrate a bounding-box food detector (e.g., `OWL-ViT` or `FoodSeg103`) prior to CLIP classification to isolate individual bowls on crowded *thalis* cleanly.
3. **Standardized Database Verification:** Expand `nutrition_db.csv` beyond 100 items and cross-verify every macro and micronutrient entry against official **IFCT** and **USDA FoodData Central** APIs.
4. **Clinical & Barcode Integration:** Add packaged-food barcode scanning and clinical validation for pediatric, athletic, and therapeutic nutrition use cases.

---

## 9. References

1. Mifflin, M. D., St Jeor, S. T., et al. (1990). *A new predictive equation for resting energy expenditure in healthy individuals*. American Journal of Clinical Nutrition, 51(2), 241–247.
2. Radford, A., et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision (CLIP)*. ICML / OpenAI (`openai/clip-vit-base-patch32`).
3. Bossard, L., Guillaumin, M., & Van Gool, L. (2014). *Food-101 – Mining Discriminative Components with Random Forests*. ECCV.
4. World Health Organization (WHO). *Body Mass Index (BMI) Classification*.
5. Longvah, T., Ananthan, R., Bhaskarachary, K., & Venkaiah, K. (2017). *Indian Food Composition Tables (IFCT)*. National Institute of Nutrition (NIN), ICMR.
6. U.S. Department of Agriculture (USDA). *FoodData Central*.
7. Streamlit Documentation — [docs.streamlit.io](https://docs.streamlit.io) & Hugging Face Transformers — [huggingface.co/docs/transformers](https://huggingface.co/docs/transformers).
