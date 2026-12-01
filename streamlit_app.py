"""NutriVision — AI-Powered Meal Analyzer & Personalized Diet Planner."""

from datetime import date

import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

from services.alternatives import get_healthy_alternatives, load_alternatives_map
from services.bmi_calculator import (
    ACTIVITY_MULTIPLIERS,
    GOAL_CALORIE_ADJUSTMENTS,
    calculate_daily_targets,
    feet_inches_to_cm,
    lbs_to_kg,
)
from services.daily_tracker import (
    get_day_log,
    load_daily_logs,
    render_water_bottle_svg,
    save_daily_logs,
    summarize_consumed_nutrition,
)
from services.diet_planner import generate_diet_plan, load_meal_templates
from services.food_recognition import predict_food, predict_plate_items
from services.nutrition_lookup import (
    format_food_name,
    get_all_foods,
    get_categories,
    get_cuisines,
    get_food_macros,
    load_nutrition_db,
    search_foods,
)

LOW_CONFIDENCE_THRESHOLD = 0.12


@st.cache_data
def get_cached_data():
    """Load and cache CSV and JSON data files."""
    df = load_nutrition_db()
    alts_map = load_alternatives_map()
    templates = load_meal_templates()
    return df, alts_map, templates


def _inject_custom_css() -> None:
    """Apply clean, modern styling that works in both light and dark Streamlit themes."""
    st.html(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1200px;
        }
        .nv-hero {
            background: linear-gradient(135deg, #0ea5e9 0%, #10b981 100%);
            padding: 1.4rem 1.8rem;
            border-radius: 16px;
            color: #ffffff;
            margin-bottom: 1.2rem;
            box-shadow: 0 8px 24px rgba(14, 165, 233, 0.18);
        }
        .nv-hero h1 {
            margin: 0;
            font-size: 2rem;
            font-weight: 800;
            letter-spacing: -0.02em;
        }
        .nv-hero p {
            margin: 0.35rem 0 0 0;
            font-size: 0.95rem;
            opacity: 0.95;
        }
        .nv-disclaimer {
            background: rgba(255, 255, 255, 0.16);
            border-radius: 10px;
            padding: 0.5rem 0.85rem;
            margin-top: 0.75rem;
            font-size: 0.82rem;
            line-height: 1.35;
        }
        div[data-testid="stMetric"] {
            background: rgba(148, 163, 184, 0.08);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 14px;
            padding: 0.85rem 1rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
        }
        div[data-testid="stTabs"] button[data-baseweb="tab"] {
            border-radius: 10px 10px 0 0;
            padding: 0.55rem 1rem;
            font-weight: 600;
        }
        div.stButton > button {
            border-radius: 10px;
            font-weight: 600;
            transition: transform 0.12s ease, box-shadow 0.12s ease;
        }
        div.stButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 4px 12px rgba(14, 165, 233, 0.18);
        }
        </style>
        """
    )


def main() -> None:
    st.set_page_config(page_title="NutriVision", page_icon="🥗", layout="wide")
    _inject_custom_css()

    st.html(
        """
        <div class="nv-hero">
            <h1>🥗 NutriVision</h1>
            <p>AI-Powered Meal Recognition, Macro Analytics, Smart Swaps & Daily Hydration Tracker</p>
            <div class="nv-disclaimer">
                <strong>Disclaimer:</strong> Estimates only — not medical advice. Approximate food values should be verified against IFCT or USDA FoodData Central.
            </div>
        </div>
        """
    )

    df, alts_map, templates = get_cached_data()
    all_foods = get_all_foods(df)

    # Sidebar: User Profile & Diet Preference
    with st.sidebar:
        st.header("User Profile")
        height_unit = st.radio("Height Unit", options=["cm", "ft & in"], horizontal=True)
        if height_unit == "cm":
            height_cm = st.number_input("Height (cm)", min_value=0.0, max_value=250.0, value=170.0, step=1.0)
        else:
            col_ft, col_in = st.columns(2)
            with col_ft:
                height_ft = st.number_input("Feet", min_value=0, max_value=8, value=5, step=1)
            with col_in:
                height_in = st.number_input("Inches", min_value=0.0, max_value=11.9, value=7.0, step=0.5)
            height_cm = feet_inches_to_cm(float(height_ft), float(height_in)) if (height_ft > 0 or height_in > 0) else 0.0
            if height_cm > 0:
                st.caption(f"Converted height: {height_cm:.1f} cm")

        weight_unit = st.radio("Weight Unit", options=["kg", "lbs"], horizontal=True)
        if weight_unit == "kg":
            weight_kg = st.number_input("Weight (kg)", min_value=0.0, max_value=300.0, value=70.0, step=0.5)
        else:
            weight_lbs = st.number_input("Weight (lbs)", min_value=0.0, max_value=660.0, value=154.0, step=1.0)
            weight_kg = lbs_to_kg(float(weight_lbs)) if weight_lbs > 0 else 0.0
            if weight_kg > 0:
                st.caption(f"Converted weight: {weight_kg:.1f} kg")

        age = st.number_input("Age (years)", min_value=0, max_value=120, value=25, step=1)
        gender = st.selectbox("Gender", options=["Male", "Female"])
        activity_level = st.selectbox(
            "Activity Level",
            options=list(ACTIVITY_MULTIPLIERS.keys()),
            index=2,
        )
        goal = st.selectbox("Goal", options=list(GOAL_CALORIE_ADJUSTMENTS.keys()), index=1)

        st.subheader("Diet Preferences & Allergies")
        diet_pref = st.radio(
            "Diet Preference",
            options=["Non-Vegetarian", "Vegetarian", "Vegan", "Custom"],
            index=1,
        )
        custom_diet_note = ""
        if diet_pref == "Custom":
            custom_diet_note = st.text_input(
                "Custom Diet Preference",
                placeholder="e.g., Jain, Keto, Eggetarian, Low-Sodium",
            )
        lactose_intolerant = st.checkbox("Lactose Intolerant (exclude dairy)", value=False)
        allergies = st.multiselect(
            "Allergies (if any)",
            options=["dairy", "gluten", "nuts", "peanuts", "soy", "egg", "fish", "sesame"],
        )
        custom_exclude = st.text_input(
            "Exclude specific foods/ingredients (comma-separated)",
            placeholder="e.g., paneer, mushroom, spicy",
        )
        veg_only = diet_pref in ("Vegetarian", "Vegan")

        st.divider()
        st.info("Estimates only — not a substitute for professional medical or dietary advice.")

    # Validate profile inputs
    targets = None
    profile_error = None
    if height_cm <= 0 or weight_kg <= 0 or age <= 0:
        profile_error = "Please enter valid positive values for Height (> 0 cm), Weight (> 0 kg), and Age (> 0 years)."
    else:
        try:
            targets = calculate_daily_targets(
                weight_kg=float(weight_kg),
                height_cm=float(height_cm),
                age=int(age),
                gender=gender,
                activity_level=activity_level,
                goal=goal,
            )
        except ValueError as exc:
            profile_error = str(exc)

    if profile_error:
        st.error(profile_error)

    if targets and targets["is_underage"]:
        st.warning(
            "Note: You entered an age under 18. Adult BMI categories and Mifflin-St Jeor BMR "
            "formulas may not apply accurately to children or adolescents."
        )

    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Profile & BMI", "Analyze Meal", "Healthy Alternatives", "Diet Plan", "Daily Log & Water"]
    )

    if "daily_logs" not in st.session_state:
        st.session_state["daily_logs"] = load_daily_logs()
    if "tracking_date" not in st.session_state:
        st.session_state["tracking_date"] = date.today()

    # ---------------- TAB 1: Profile & BMI ----------------
    with tab1:
        st.subheader("Body Metrics & Daily Nutritional Targets")
        if targets is None:
            st.info("Fix the profile inputs in the sidebar to view your BMI and daily targets.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("BMI", f"{targets['bmi']}")
            c2.metric("BMI Category", str(targets["bmi_category"]))
            c3.metric("BMR (Mifflin-St Jeor)", f"{targets['bmr']} kcal/day")
            c4.metric("TDEE", f"{targets['tdee']} kcal/day")

            st.divider()
            st.subheader(f"Daily Targets ({goal})")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Target Calories", f"{int(targets['target_calories'])} kcal")
            m2.metric("Protein Target", f"{targets['protein_g']} g")
            m3.metric("Carbs Target", f"{targets['carbs_g']} g")
            m4.metric("Fat Target", f"{targets['fat_g']} g")

    # ---------------- TAB 2: Analyze Meal ----------------
    with tab2:
        st.subheader("Upload a Food Photo & Analyze Macros")
        analysis_mode = st.radio(
            "Analysis Mode",
            options=["Multi-Item Plate (2–8 items)", "Single Dish"],
            index=0,
            horizontal=True,
        )
        uploaded_file = st.file_uploader(
            "Upload meal image (JPG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
        )

        default_food = st.session_state.get("selected_food", all_foods[0])
        if "plate_items" not in st.session_state:
            st.session_state["plate_items"] = []

        if uploaded_file is None:
            st.info("No image uploaded yet. Upload a food photo above, or search and select foods manually below.")
        else:
            col_img, col_pred = st.columns([1, 1])
            image = Image.open(uploaded_file)
            with col_img:
                st.image(image, caption="Uploaded Meal", use_container_width=True)

            with col_pred:
                if analysis_mode == "Single Dish":
                    preds, pred_error = predict_food(image, top_k=3, candidate_foods=all_foods)
                    if pred_error:
                        st.warning(
                            f"Could not run automatic food recognition ({pred_error}). "
                            "Please select the food manually below."
                        )
                    elif preds:
                        st.markdown("**Top 3 Model Predictions:**")
                        pred_df = pd.DataFrame(
                            [
                                {
                                    "Food": p["display_name"],
                                    "Confidence": f"{float(p['score']) * 100:.1f}%",
                                    "In Database": "Yes" if p["label"] in all_foods else "No",
                                }
                                for p in preds
                            ]
                        )
                        st.dataframe(pred_df, hide_index=True, use_container_width=True)

                        top_label = str(preds[0]["label"])
                        top_score = float(preds[0]["score"])
                        if top_label in all_foods and top_score >= LOW_CONFIDENCE_THRESHOLD:
                            default_food = top_label
                        elif top_label not in all_foods:
                            st.warning(
                                f"Top prediction '{format_food_name(top_label)}' is not in our database. "
                                "Please search and choose the closest food manually below."
                            )
                        else:
                            st.warning(
                                f"Low prediction confidence ({top_score * 100:.1f}%). "
                                "Please confirm or search the food manually below."
                            )
                else:
                    plate_preds, pred_error = predict_plate_items(image, max_items=8, candidate_foods=all_foods)
                    if pred_error:
                        st.warning(
                            f"Could not run multi-item detection ({pred_error}). "
                            "You can still add 2–3+ foods manually to your plate below."
                        )
                    elif plate_preds:
                        st.markdown("**Detected Plate Items (Full + 3×3 Grid Regions):**")
                        plate_pred_df = pd.DataFrame(
                            [
                                {
                                    "Detected Food": p["display_name"],
                                    "Region": p["region"],
                                    "Confidence": f"{float(p['score']) * 100:.1f}%",
                                    "In Database": "Yes" if p["label"] in all_foods else "No",
                                }
                                for p in plate_preds
                            ]
                        )
                        st.dataframe(plate_pred_df, hide_index=True, use_container_width=True)

                        detected_in_db = [str(p["label"]) for p in plate_preds if str(p["label"]) in all_foods]
                        upload_sig = f"{uploaded_file.name}_{uploaded_file.size}"
                        if st.session_state.get("last_plate_upload") != upload_sig:
                            st.session_state["last_plate_upload"] = upload_sig
                            if detected_in_db:
                                st.session_state["plate_items"] = [
                                    {
                                        "food": f,
                                        "portion_g": int(
                                            max(25, min(600, round(float(get_food_macros(df, f)["default_serving_g"]))))
                                        ),
                                    }
                                    for f in detected_in_db
                                ]
                                default_food = detected_in_db[0]
                            else:
                                st.warning(
                                    "Detected items were not found in the nutrition CSV. "
                                    "Use the search box below to add the items on your plate."
                                )

        st.markdown("#### Select or Confirm Food")
        col_search, col_cuisine, col_cat = st.columns([2, 1, 1])
        with col_search:
            food_query = st.text_input(
                "Search Food",
                placeholder="Search by name, cuisine, or type (e.g., paneer, dosa, mexican)...",
            )
        with col_cuisine:
            selected_cuisine = st.selectbox("Cuisine", options=["All"] + get_cuisines(df))
        with col_cat:
            selected_category = st.selectbox("Food Type", options=["All"] + get_categories(df))

        matching_foods = search_foods(
            df,
            query=food_query,
            cuisine=selected_cuisine,
            category=selected_category,
        )
        if not matching_foods:
            st.warning("No foods matched your search/filter. Showing all 100 foods instead.")
            matching_foods = all_foods

        food_meta = df.set_index("food")[["cuisine", "category"]].to_dict("index")
        default_index = matching_foods.index(default_food) if default_food in matching_foods else 0
        selected_food = st.selectbox(
            f"Choose Food ({len(matching_foods)} available)",
            options=matching_foods,
            index=default_index,
            format_func=lambda f: f"{format_food_name(f)} — {food_meta[f]['cuisine']} ({food_meta[f]['category']})",
        )
        st.session_state["selected_food"] = selected_food

        meal_macros = None
        meal_title = ""

        if analysis_mode == "Single Dish":
            base_info = get_food_macros(df, selected_food)
            default_serving = int(max(25, min(600, round(float(base_info["default_serving_g"])))))
            portion_g = st.slider(
                "Portion Size (grams)",
                min_value=25,
                max_value=600,
                value=default_serving,
                step=5,
            )
            st.session_state["selected_portion_g"] = portion_g
            meal_macros = get_food_macros(df, selected_food, portion_g=portion_g)
            if meal_macros:
                meal_title = f"{meal_macros['display_name']} ({portion_g}g)"
        else:
            col_add, col_clear = st.columns([1, 1])
            with col_add:
                if st.button("➕ Add Selected Food to Plate", use_container_width=True):
                    base_info = get_food_macros(df, selected_food)
                    default_serving = int(max(25, min(600, round(float(base_info["default_serving_g"])))))
                    st.session_state["plate_items"].append({"food": selected_food, "portion_g": default_serving})
            with col_clear:
                if st.button("🗑️ Clear Plate", use_container_width=True):
                    st.session_state["plate_items"] = []

            if not st.session_state["plate_items"]:
                st.info("Your plate is empty. Upload a plate photo or click 'Add Selected Food to Plate' to add 2–3+ items.")
            else:
                st.markdown("#### Items on Your Plate")
                combined = {"calories": 0.0, "protein_g": 0.0, "carbs_g": 0.0, "fat_g": 0.0, "fiber_g": 0.0}
                remove_idx = None
                for idx, item in enumerate(st.session_state["plate_items"]):
                    c_name, c_slider, c_cal, c_rm = st.columns([2, 3, 2, 1])
                    item_food = item["food"]
                    with c_name:
                        st.write(f"**{idx + 1}. {format_food_name(item_food)}**")
                        st.caption(f"{food_meta[item_food]['cuisine']}")
                    with c_slider:
                        new_portion = st.slider(
                            f"Portion (g) #{idx + 1}",
                            min_value=25,
                            max_value=600,
                            value=int(item["portion_g"]),
                            step=5,
                            key=f"plate_portion_{idx}_{item_food}",
                            label_visibility="collapsed",
                        )
                        st.session_state["plate_items"][idx]["portion_g"] = new_portion
                    item_macros = get_food_macros(df, item_food, portion_g=new_portion)
                    if item_macros:
                        combined["calories"] += float(item_macros["calories"])
                        combined["protein_g"] += float(item_macros["protein_g"])
                        combined["carbs_g"] += float(item_macros["carbs_g"])
                        combined["fat_g"] += float(item_macros["fat_g"])
                        combined["fiber_g"] += float(item_macros["fiber_g"])
                        with c_cal:
                            st.write(f"{item_macros['calories']} kcal | {item_macros['protein_g']}g P")
                    with c_rm:
                        if st.button("✖", key=f"remove_plate_{idx}"):
                            remove_idx = idx

                if remove_idx is not None:
                    st.session_state["plate_items"].pop(remove_idx)
                    st.rerun()

                meal_macros = {k: round(v, 1) for k, v in combined.items()}
                meal_title = f"Combined Plate ({len(st.session_state['plate_items'])} items)"
                # Sync primary item for Healthy Alternatives tab
                st.session_state["selected_food"] = st.session_state["plate_items"][0]["food"]
                st.session_state["selected_portion_g"] = st.session_state["plate_items"][0]["portion_g"]

        if meal_macros:
            st.markdown(f"### Nutritional Breakdown: {meal_title}")
            macro_table = pd.DataFrame(
                [
                    {"Nutrient": "Calories", "Amount": f"{meal_macros['calories']} kcal"},
                    {"Nutrient": "Protein", "Amount": f"{meal_macros['protein_g']} g"},
                    {"Nutrient": "Carbohydrates", "Amount": f"{meal_macros['carbs_g']} g"},
                    {"Nutrient": "Fat", "Amount": f"{meal_macros['fat_g']} g"},
                    {"Nutrient": "Fiber", "Amount": f"{meal_macros['fiber_g']} g"},
                ]
            )

            c_table, c_chart = st.columns([1, 1])
            with c_table:
                st.dataframe(macro_table, hide_index=True, use_container_width=True)
            with c_chart:
                pie_df = pd.DataFrame(
                    {
                        "Macro": ["Protein (g)", "Carbs (g)", "Fat (g)"],
                        "Grams": [
                            meal_macros["protein_g"],
                            meal_macros["carbs_g"],
                            meal_macros["fat_g"],
                        ],
                    }
                )
                fig = px.pie(pie_df, names="Macro", values="Grams", title="Macronutrient Split (g)")
                st.plotly_chart(fig, use_container_width=True)

            if targets is not None:
                st.markdown("#### Meal vs. Daily Targets")
                for label, meal_val, target_val, unit in [
                    ("Calories", float(meal_macros["calories"]), float(targets["target_calories"]), "kcal"),
                    ("Protein", float(meal_macros["protein_g"]), float(targets["protein_g"]), "g"),
                    ("Carbs", float(meal_macros["carbs_g"]), float(targets["carbs_g"]), "g"),
                    ("Fat", float(meal_macros["fat_g"]), float(targets["fat_g"]), "g"),
                ]:
                    ratio = min(meal_val / max(target_val, 1.0), 1.0)
                    pct = (meal_val / max(target_val, 1.0)) * 100.0
                    st.write(f"**{label}:** {meal_val:.1f} / {target_val:.1f} {unit} ({pct:.1f}%)")
                    st.progress(ratio)

            if st.button("📌 Log This Meal to Daily Tracker", key="log_analyzed_meal"):
                default_water_goal = max(2000, int(round(weight_kg * 35, -2))) if weight_kg > 0 else 2500
                day_log = get_day_log(
                    st.session_state["daily_logs"],
                    st.session_state["tracking_date"],
                    default_water_goal_ml=default_water_goal,
                )
                day_log["logged_meals"].append(
                    {
                        "name": meal_title,
                        "calories": float(meal_macros["calories"]),
                        "protein_g": float(meal_macros["protein_g"]),
                        "carbs_g": float(meal_macros["carbs_g"]),
                        "fat_g": float(meal_macros["fat_g"]),
                        "consumed": True,
                    }
                )
                save_daily_logs(st.session_state["daily_logs"])
                st.success(f"Logged '{meal_title}' to {st.session_state['tracking_date'].isoformat()} in Daily Log & Water!")

    # ---------------- TAB 3: Healthy Alternatives ----------------
    with tab3:
        current_food = st.session_state.get("selected_food", all_foods[0])
        current_portion = st.session_state.get("selected_portion_g", None)
        st.subheader(f"Healthier Alternatives for {format_food_name(current_food)}")

        swaps = get_healthy_alternatives(
            food_name=current_food,
            df=df,
            alts_map=alts_map,
            portion_g=current_portion,
            veg_only=veg_only,
            diet_pref=diet_pref,
            lactose_intolerant=lactose_intolerant,
            allergies=allergies,
            custom_exclude=custom_exclude,
            max_results=3,
        )

        if not swaps:
            st.info("No lower-calorie alternatives found for this item under your current diet filter.")
        else:
            cols = st.columns(len(swaps))
            for col, swap in zip(cols, swaps):
                with col:
                    st.markdown(f"#### {swap['display_name']}")
                    st.caption(f"Serving: {swap['serving_g']}g | {'Veg' if swap['is_veg'] else 'Non-Veg'}")
                    st.metric(
                        "Calories",
                        f"{swap['calories']} kcal",
                        delta=f"{swap['cal_diff']:+.1f} kcal",
                        delta_color="inverse",
                    )
                    st.metric(
                        "Protein",
                        f"{swap['protein_g']} g",
                        delta=f"{swap['protein_diff']:+.1f} g",
                    )
                    st.write(f"**Carbs:** {swap['carbs_g']} g ({swap['carbs_diff']:+.1f} g)")
                    st.write(f"**Fat:** {swap['fat_g']} g ({swap['fat_diff']:+.1f} g)")
                    st.info(swap["reason"])

    # ---------------- TAB 4: Diet Plan ----------------
    with tab4:
        diet_label = f"{diet_pref} ({custom_diet_note})" if (diet_pref == "Custom" and custom_diet_note.strip()) else diet_pref
        st.subheader(f"1-Day Personalized Diet Plan ({diet_label})")
        active_filters = []
        if lactose_intolerant:
            active_filters.append("Lactose-Free")
        if allergies:
            active_filters.append(f"No {', '.join(allergies)}")
        if custom_exclude.strip():
            active_filters.append(f"Excluding: {custom_exclude.strip()}")
        if active_filters:
            st.caption("Active filters: " + " | ".join(active_filters))

        if targets is None:
            plan = None
            st.info("Enter valid profile details in the sidebar to generate your 1-day diet plan.")
        else:
            plan = generate_diet_plan(
                target_calories=float(targets["target_calories"]),
                target_protein_g=float(targets["protein_g"]),
                veg_only=veg_only,
                df=df,
                templates=templates,
                diet_pref=diet_pref,
                lactose_intolerant=lactose_intolerant,
                allergies=allergies,
                custom_exclude=custom_exclude,
            )
            if plan.get("fallback_slots"):
                st.warning(
                    f"No exact template matched all filters for: {', '.join(plan['fallback_slots'])}. "
                    "Showing closest available options."
                )

            plan_df = pd.DataFrame(
                [
                    {
                        "Meal": m["slot"],
                        "Plan": m["name"],
                        "Items": m["items_summary"],
                        "Calories (kcal)": m["calories"],
                        "Protein (g)": m["protein_g"],
                        "Carbs (g)": m["carbs_g"],
                        "Fat (g)": m["fat_g"],
                        "Fiber (g)": m["fiber_g"],
                    }
                    for m in plan["meals"]
                ]
            )
            st.dataframe(plan_df, hide_index=True, use_container_width=True)

            totals = plan["totals"]
            st.markdown("#### Daily Plan Totals vs. Targets")
            t1, t2, t3, t4 = st.columns(4)
            t1.metric(
                "Total Calories",
                f"{totals['calories']} kcal",
                delta=f"Target: {int(targets['target_calories'])} kcal",
            )
            t2.metric(
                "Total Protein",
                f"{totals['protein_g']} g",
                delta=f"Target: {targets['protein_g']} g",
            )
            t3.metric(
                "Total Carbs",
                f"{totals['carbs_g']} g",
                delta=f"Target: {targets['carbs_g']} g",
            )
            t4.metric(
                "Total Fat",
                f"{totals['fat_g']} g",
                delta=f"Target: {targets['fat_g']} g",
            )

            if plan["within_10_pct"]:
                st.success(
                    f"Plan calories are within {plan['calorie_diff_pct']}% of your daily target (<= 10% tolerance)."
                )
            else:
                st.warning(
                    f"Closest template combination is {plan['calorie_diff_pct']}% away from your calorie target."
                )

    # ---------------- TAB 5: Daily Log & Water ----------------
    with tab5:
        st.subheader("Daily Meal Checklist & Water Tracker")
        selected_date = st.date_input(
            "Select Date",
            value=st.session_state["tracking_date"],
            key="tracker_date_input",
        )
        st.session_state["tracking_date"] = selected_date

        default_water_goal = max(2000, int(round(weight_kg * 35, -2))) if weight_kg > 0 else 2500
        day_log = get_day_log(
            st.session_state["daily_logs"],
            selected_date,
            default_water_goal_ml=default_water_goal,
        )

        col_water, col_meals = st.columns([1, 1.4])

        # ---- Water Tracker ----
        with col_water:
            st.markdown("### 💧 Water Tracker")
            water_goal = st.number_input(
                "Daily Water Goal (ml)",
                min_value=500,
                max_value=6000,
                value=int(day_log.get("water_goal_ml", default_water_goal)),
                step=250,
                key=f"water_goal_{selected_date.isoformat()}",
            )
            if water_goal != day_log.get("water_goal_ml"):
                day_log["water_goal_ml"] = int(water_goal)
                save_daily_logs(st.session_state["daily_logs"])

            consumed_ml = int(day_log.get("water_ml", 0))
            remaining_ml = max(0, int(water_goal) - consumed_ml)

            w1, w2 = st.columns(2)
            w1.metric("Consumed", f"{consumed_ml} ml", delta=f"{consumed_ml / 1000:.2f} L")
            w2.metric("Remaining", f"{remaining_ml} ml", delta=f"{remaining_ml / 1000:.2f} L")

            st.html(render_water_bottle_svg(consumed_ml, water_goal))

            b1, b2, b3 = st.columns(3)
            with b1:
                if st.button("+250 ml (Glass)", use_container_width=True, key="add_250"):
                    day_log["water_ml"] = consumed_ml + 250
                    save_daily_logs(st.session_state["daily_logs"])
                    st.rerun()
            with b2:
                if st.button("+500 ml (Bottle)", use_container_width=True, key="add_500"):
                    day_log["water_ml"] = consumed_ml + 500
                    save_daily_logs(st.session_state["daily_logs"])
                    st.rerun()
            with b3:
                if st.button("+1000 ml", use_container_width=True, key="add_1000"):
                    day_log["water_ml"] = consumed_ml + 1000
                    save_daily_logs(st.session_state["daily_logs"])
                    st.rerun()

            b4, b5 = st.columns(2)
            with b4:
                if st.button("−250 ml", use_container_width=True, key="sub_250"):
                    day_log["water_ml"] = max(0, consumed_ml - 250)
                    save_daily_logs(st.session_state["daily_logs"])
                    st.rerun()
            with b5:
                if st.button("Reset Water", use_container_width=True, key="reset_water"):
                    day_log["water_ml"] = 0
                    save_daily_logs(st.session_state["daily_logs"])
                    st.rerun()

            if consumed_ml >= int(water_goal):
                st.success("Daily hydration goal reached!")

        # ---- Daily Meal Checklist (Cross-Down List) ----
        with col_meals:
            st.markdown(f"### ✅ Meals Consumed on {selected_date.strftime('%b %d, %Y')}")
            plan_meals = plan["meals"] if plan else []
            checked_slots = list(day_log.get("checked_slots", []))

            if plan_meals:
                st.markdown("**Planned Meals (check off to cross out):**")
                updated_slots = []
                for meal in plan_meals:
                    slot = str(meal["slot"])
                    is_checked = slot in checked_slots
                    label = f"**{slot}:** {meal['name']} — {meal['calories']} kcal | {meal['protein_g']}g P"
                    display_label = f"~~{label}~~" if is_checked else label
                    if st.checkbox(
                        display_label,
                        value=is_checked,
                        key=f"chk_slot_{selected_date.isoformat()}_{slot}",
                    ):
                        updated_slots.append(slot)

                if set(updated_slots) != set(checked_slots):
                    day_log["checked_slots"] = updated_slots
                    save_daily_logs(st.session_state["daily_logs"])
                    st.rerun()

            st.markdown("**Additional / Analyzed Meals:**")
            logged_meals = day_log.get("logged_meals", [])
            if not logged_meals:
                st.caption("No extra meals logged for this date yet. Add one below or from Tab 2.")
            else:
                rm_idx = None
                changed = False
                for idx, item in enumerate(logged_meals):
                    c_chk, c_del = st.columns([5, 1])
                    is_done = bool(item.get("consumed", True))
                    item_txt = f"{item['name']} — {item['calories']} kcal | {item['protein_g']}g P"
                    with c_chk:
                        new_done = st.checkbox(
                            f"~~{item_txt}~~" if is_done else item_txt,
                            value=is_done,
                            key=f"chk_logged_{selected_date.isoformat()}_{idx}",
                        )
                        if new_done != is_done:
                            item["consumed"] = new_done
                            changed = True
                    with c_del:
                        if st.button("✖", key=f"del_logged_{selected_date.isoformat()}_{idx}"):
                            rm_idx = idx
                if rm_idx is not None:
                    logged_meals.pop(rm_idx)
                    save_daily_logs(st.session_state["daily_logs"])
                    st.rerun()
                elif changed:
                    save_daily_logs(st.session_state["daily_logs"])
                    st.rerun()

            with st.expander("➕ Quick-Add Food to This Date"):
                quick_food = st.selectbox(
                    "Food",
                    options=all_foods,
                    format_func=format_food_name,
                    key="quick_add_food",
                )
                q_base = get_food_macros(df, quick_food)
                q_default = int(max(25, min(600, round(float(q_base["default_serving_g"])))))
                quick_portion = st.slider(
                    "Portion (g)",
                    min_value=25,
                    max_value=600,
                    value=q_default,
                    step=5,
                    key="quick_add_portion",
                )
                if st.button("Add to Date Log", key="btn_quick_add_date"):
                    q_macros = get_food_macros(df, quick_food, portion_g=quick_portion)
                    if q_macros:
                        logged_meals.append(
                            {
                                "name": f"{q_macros['display_name']} ({quick_portion}g)",
                                "calories": float(q_macros["calories"]),
                                "protein_g": float(q_macros["protein_g"]),
                                "carbs_g": float(q_macros["carbs_g"]),
                                "fat_g": float(q_macros["fat_g"]),
                                "consumed": True,
                            }
                        )
                        save_daily_logs(st.session_state["daily_logs"])
                        st.rerun()

            st.divider()
            consumed_totals = summarize_consumed_nutrition(
                plan_meals=plan_meals,
                checked_slots=day_log.get("checked_slots", []),
                logged_meals=logged_meals,
            )
            st.markdown("#### Consumed Summary for Selected Date")
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Calories", f"{consumed_totals['calories']} kcal")
            s2.metric("Protein", f"{consumed_totals['protein_g']} g")
            s3.metric("Carbs", f"{consumed_totals['carbs_g']} g")
            s4.metric("Fat", f"{consumed_totals['fat_g']} g")

            if targets is not None:
                cal_ratio = min(consumed_totals["calories"] / max(float(targets["target_calories"]), 1.0), 1.0)
                cal_pct = consumed_totals["calories"] / max(float(targets["target_calories"]), 1.0) * 100.0
                st.write(
                    f"**Daily Calorie Progress:** {consumed_totals['calories']:.0f} / "
                    f"{int(targets['target_calories'])} kcal ({cal_pct:.1f}%)"
                )
                st.progress(cal_ratio)


if __name__ == "__main__":
    main()
