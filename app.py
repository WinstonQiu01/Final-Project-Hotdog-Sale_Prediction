import streamlit as st
import requests
import folium
import pandas as pd
import numpy as np
from geopy.geocoders import Nominatim
from streamlit_folium import st_folium
from datetime import date, timedelta
import holidays
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error


# =============================
# Page Setup
# =============================

st.set_page_config(page_title="HotDog Forecast", page_icon="🌭", layout="wide")

st.title("🌭 HotDog Forecast")
st.subheader("Rule-Based + Machine Learning Prep Recommendation Tool")

st.write(
    "This app helps a hot dog vendor estimate future demand using location, weather forecast, "
    "holiday status, recent sales, historical sales data, rule-based forecasting, and a trained machine learning model."
)


# =============================
# Helper Functions
# =============================

def geocode_location(location_text):
    """Convert typed location into latitude and longitude."""
    try:
        geolocator = Nominatim(user_agent="hotdog_forecast_app")
        location = geolocator.geocode(location_text)
        return location
    except Exception:
        return None


def get_weather_forecast(lat, lon, start_date, end_date):
    """Get weather forecast from Open-Meteo for selected date range."""
    start_string = start_date.strftime("%Y-%m-%d")
    end_string = end_date.strftime("%Y-%m-%d")

    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}"
        f"&longitude={lon}"
        f"&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max"
        f"&temperature_unit=fahrenheit"
        f"&timezone=auto"
        f"&start_date={start_string}"
        f"&end_date={end_string}"
    )

    try:
        response = requests.get(url, timeout=10)

        if response.status_code != 200:
            return None

        data = response.json()

        if "daily" not in data:
            return None

        return data

    except Exception:
        return None


def calculate_sales_trend(sales_list):
    """Estimate whether sales are increasing, decreasing, or flat."""
    first_half = sum(sales_list[:3]) / 3
    second_half = sum(sales_list[-3:]) / 3

    if second_half > first_half * 1.1:
        return "Increasing"
    elif second_half < first_half * 0.9:
        return "Decreasing"
    else:
        return "Flat"


def sales_trend_to_number(sales_trend):
    """Convert sales trend into numeric format."""
    if sales_trend == "Increasing":
        return 1
    elif sales_trend == "Decreasing":
        return -1
    else:
        return 0


def month_to_number(month):
    """Convert month name into number."""
    months = {
        "January": 1,
        "February": 2,
        "March": 3,
        "April": 4,
        "May": 5,
        "June": 6,
        "July": 7,
        "August": 8,
        "September": 9,
        "October": 10,
        "November": 11,
        "December": 12
    }
    return months.get(month, 1)


def day_to_number(day):
    """Convert day name into number."""
    days = {
        "Monday": 1,
        "Tuesday": 2,
        "Wednesday": 3,
        "Thursday": 4,
        "Friday": 5,
        "Saturday": 6,
        "Sunday": 7
    }
    return days.get(day, 1)


def location_type_to_number(location_type):
    """Convert location environment into numeric value."""
    mapping = {
        "Beach / tourist area": 8,
        "Campus": 5,
        "Downtown": 6,
        "Office district": 4,
        "Park": 6,
        "Sports area": 7,
        "Residential area": 3,
        "Transit station": 6,
        "Event venue": 7,
        "Other": 4
    }
    return mapping.get(location_type, 4)


def estimate_location_demand_score(location_text, location_type, day, month, is_holiday):
    """
    Estimate foot traffic / tourist demand using location context.
    This is a proxy, not real-time tourism data.
    """
    score = 50
    text = location_text.lower() if location_text else ""

    # Weekend effect
    if day in ["Friday", "Saturday", "Sunday"]:
        score += 15

    # Seasonal effect
    if month in ["May", "June", "July", "August"]:
        score += 15
    elif month in ["December", "January", "February"]:
        score -= 10

    # Location type effect
    if location_type == "Beach / tourist area":
        score += 25
    elif location_type in ["Park", "Sports area", "Event venue", "Transit station"]:
        score += 15
    elif location_type == "Downtown":
        score += 10
    elif location_type == "Office district":
        if day in ["Saturday", "Sunday"]:
            score -= 20
        else:
            score += 10
    elif location_type == "Campus":
        if is_holiday:
            score -= 20
        else:
            score += 10
    elif location_type == "Residential area":
        score -= 5

    # Keyword-based location signals
    tourist_keywords = [
        "beach", "pier", "boardwalk", "tourist", "museum", "stadium",
        "arena", "park", "zoo", "aquarium", "downtown", "square",
        "market", "festival", "mall", "station", "university", "campus",
        "college", "harbor", "waterfront", "amusement", "shopping"
    ]

    for keyword in tourist_keywords:
        if keyword in text:
            score += 5

    # Holiday effect
    if is_holiday:
        if location_type in ["Beach / tourist area", "Park", "Event venue"]:
            score += 15
        elif location_type in ["Campus", "Office district"]:
            score -= 15
        else:
            score += 5

    score = max(0, min(score, 100))

    if score >= 75:
        level = "High"
    elif score >= 45:
        level = "Medium"
    else:
        level = "Low"

    return level, score


# =============================
# Rule-Based Forecasting Logic
# =============================

def rule_based_prediction(
    average_sales,
    sales_trend,
    month,
    day,
    location_type,
    traffic_level,
    traffic_score,
    is_holiday,
    high_temp,
    low_temp,
    rain_probability
):
    """Estimate recommended prep quantity using transparent business rules."""
    recommended_prep = average_sales
    avg_temp = (high_temp + low_temp) / 2

    # Weather adjustment
    if avg_temp >= 75:
        recommended_prep += 15
    elif avg_temp <= 45:
        recommended_prep -= 15

    if rain_probability >= 60:
        recommended_prep -= 20
    elif rain_probability >= 30:
        recommended_prep -= 10

    # Weekend adjustment
    if day in ["Friday", "Saturday", "Sunday"]:
        recommended_prep += 15

    # Seasonal adjustment
    if month in ["May", "June", "July", "August"]:
        recommended_prep += 10
    elif month in ["December", "January", "February"]:
        recommended_prep -= 10

    # Location environment adjustment
    if location_type in ["Beach / tourist area", "Park", "Sports area", "Transit station", "Event venue"]:
        recommended_prep += 15
    elif location_type == "Office district" and day in ["Saturday", "Sunday"]:
        recommended_prep -= 15

    # Traffic adjustment
    if traffic_level == "High":
        recommended_prep += 20
    elif traffic_level == "Low":
        recommended_prep -= 10

    if traffic_score >= 85:
        recommended_prep += 10
    elif traffic_score <= 30:
        recommended_prep -= 10

    # Holiday adjustment
    if is_holiday:
        if location_type in ["Campus", "Office district"]:
            recommended_prep -= 15
        else:
            recommended_prep += 10

    # Recent sales trend adjustment
    if sales_trend == "Increasing":
        recommended_prep += 10
    elif sales_trend == "Decreasing":
        recommended_prep -= 10

    return max(round(recommended_prep), 0)


# =============================
# Fallback Synthetic ML Model
# =============================

@st.cache_resource
def train_synthetic_ml_model():
    """
    Train a Random Forest model on synthetic hot dog demand data.
    This is used when the vendor does not have historical data.
    """
    np.random.seed(42)

    rows = []

    for _ in range(800):
        avg_sales = np.random.randint(40, 200)
        month_num = np.random.randint(1, 13)
        day_num = np.random.randint(1, 8)
        high_temp = np.random.randint(35, 100)
        low_temp = high_temp - np.random.randint(5, 25)
        rain_prob = np.random.randint(0, 101)
        traffic_score = np.random.randint(20, 101)
        location_score = np.random.randint(3, 9)
        is_holiday_num = np.random.choice([0, 1], p=[0.9, 0.1])
        sales_trend_num = np.random.choice([-1, 0, 1], p=[0.25, 0.5, 0.25])

        demand = avg_sales
        avg_temp = (high_temp + low_temp) / 2

        if avg_temp >= 75:
            demand += 15
        elif avg_temp <= 45:
            demand -= 15

        if rain_prob >= 60:
            demand -= 20
        elif rain_prob >= 30:
            demand -= 10

        if day_num in [5, 6, 7]:
            demand += 15

        if month_num in [5, 6, 7, 8]:
            demand += 10
        elif month_num in [12, 1, 2]:
            demand -= 10

        demand += (traffic_score - 50) * 0.4
        demand += (location_score - 4) * 5
        demand += sales_trend_num * 10

        if is_holiday_num == 1:
            demand += 5

        demand += np.random.normal(0, 8)
        demand = max(round(demand), 0)

        rows.append(
            {
                "avg_sales": avg_sales,
                "month_num": month_num,
                "day_num": day_num,
                "high_temp": high_temp,
                "low_temp": low_temp,
                "rain_prob": rain_prob,
                "traffic_score": traffic_score,
                "location_score": location_score,
                "is_holiday": is_holiday_num,
                "sales_trend": sales_trend_num,
                "actual_demand": demand
            }
        )

    df = pd.DataFrame(rows)

    features = [
        "avg_sales",
        "month_num",
        "day_num",
        "high_temp",
        "low_temp",
        "rain_prob",
        "traffic_score",
        "location_score",
        "is_holiday",
        "sales_trend"
    ]

    X = df[features]
    y = df["actual_demand"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        max_depth=8
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)

    return model, mae, features


# =============================
# User Historical Data ML Model
# =============================

def prepare_historical_data(historical_df):
    """
    Prepare uploaded historical sales data.
    Required columns: date, sales.
    """
    df = historical_df.copy()

    df.columns = [col.lower().strip() for col in df.columns]

    if "date" not in df.columns or "sales" not in df.columns:
        return None, "CSV must include columns named 'date' and 'sales'."

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["sales"] = pd.to_numeric(df["sales"], errors="coerce")

    df = df.dropna(subset=["date", "sales"])

    if len(df) < 14:
        return None, "Please upload at least 14 rows of historical sales data."

    df = df.sort_values("date")

    latest_date = df["date"].max()
    cutoff_date = latest_date - pd.DateOffset(years=4)
    df = df[df["date"] >= cutoff_date]

    df["month_num"] = df["date"].dt.month
    df["day_num"] = df["date"].dt.dayofweek + 1

    df["avg_sales"] = df["sales"].rolling(window=7, min_periods=1).mean().shift(1)
    df["sales_trend"] = df["sales"].diff().rolling(window=3, min_periods=1).mean().shift(1)

    df["sales_trend"] = df["sales_trend"].apply(
        lambda x: 1 if x > 3 else (-1 if x < -3 else 0)
    )

    df = df.dropna(subset=["avg_sales"])

    if len(df) < 10:
        return None, "Not enough usable historical rows after processing."

    return df, None


def train_user_history_model(historical_df):
    """
    Train ML model using uploaded historical sales data.
    This uses date-based patterns because old data may not include weather.
    """
    prepared_df, error_message = prepare_historical_data(historical_df)

    if error_message:
        return None, None, None, error_message, None

    features = [
        "avg_sales",
        "month_num",
        "day_num",
        "sales_trend"
    ]

    X = prepared_df[features]
    y = prepared_df["sales"]

    if len(prepared_df) >= 30:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

        model = RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            max_depth=8
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        mae = mean_absolute_error(y_test, predictions)

    else:
        model = RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            max_depth=6
        )

        model.fit(X, y)
        mae = None

    metadata = {
        "rows_used": len(prepared_df),
        "earliest_date": prepared_df["date"].min().date(),
        "latest_date": prepared_df["date"].max().date(),
        "average_sales": round(prepared_df["sales"].mean(), 2)
    }

    return model, mae, features, None, metadata


def user_history_prediction(
    model,
    features,
    average_sales,
    month,
    day,
    sales_trend
):
    """Predict demand using user-uploaded historical data model."""
    input_data = pd.DataFrame(
        [
            {
                "avg_sales": average_sales,
                "month_num": month_to_number(month),
                "day_num": day_to_number(day),
                "sales_trend": sales_trend_to_number(sales_trend)
            }
        ]
    )

    prediction = model.predict(input_data[features])[0]

    return max(round(prediction), 0)


def synthetic_ml_prediction(
    model,
    features,
    average_sales,
    month,
    day,
    high_temp,
    low_temp,
    rain_probability,
    traffic_score,
    location_type,
    is_holiday,
    sales_trend
):
    """Use synthetic fallback ML model to predict demand."""
    input_data = pd.DataFrame(
        [
            {
                "avg_sales": average_sales,
                "month_num": month_to_number(month),
                "day_num": day_to_number(day),
                "high_temp": high_temp,
                "low_temp": low_temp,
                "rain_prob": rain_probability,
                "traffic_score": traffic_score,
                "location_score": location_type_to_number(location_type),
                "is_holiday": 1 if is_holiday else 0,
                "sales_trend": sales_trend_to_number(sales_trend)
            }
        ]
    )

    prediction = model.predict(input_data[features])[0]

    return max(round(prediction), 0)


def blended_prediction(rule_prediction_value, ml_prediction_value, history_available):
    """
    Combine rule-based and ML predictions.
    If historical user data exists, trust ML slightly more.
    If no user data exists, balance rule logic and fallback ML.
    """
    if history_available:
        final_prediction = round((rule_prediction_value * 0.3) + (ml_prediction_value * 0.7))
    else:
        final_prediction = round((rule_prediction_value * 0.4) + (ml_prediction_value * 0.6))

    return final_prediction


def generate_explanation(
    average_sales,
    rule_prediction_value,
    ml_prediction_value,
    final_prediction,
    sales_trend,
    month,
    day,
    location_type,
    traffic_level,
    traffic_score,
    holiday_name,
    high_temp,
    low_temp,
    rain_probability,
    ml_source
):
    """Create readable explanation."""
    return (
        f"The forecast starts from the recent average sales of {average_sales} hot dogs. "
        f"The rule-based forecast adjusts this number using weather, weekday/weekend effect, seasonality, "
        f"holiday status, location environment, traffic score, and recent sales trend. "
        f"The rule-based forecast is {rule_prediction_value}. "
        f"The machine learning forecast is {ml_prediction_value}, using {ml_source}. "
        f"The final blended recommendation is {final_prediction}. "
        f"For this date, the context is {day} in {month}, {location_type}, "
        f"traffic level {traffic_level} with score {traffic_score}/100, "
        f"weather forecast {low_temp}°F–{high_temp}°F with {rain_probability}% rain probability, "
        f"holiday status: {holiday_name}, and sales trend: {sales_trend}."
    )


# Train fallback synthetic model
synthetic_model, synthetic_model_mae, synthetic_features = train_synthetic_ml_model()


# =============================
# Section 1: Location
# =============================

st.markdown("## 1. Select Vendor Location")

location_input = st.text_input(
    "Enter exact vendor location",
    placeholder="Example: Santa Monica Pier, Los Angeles, CA"
)

latitude = None
longitude = None
location_name = None

if location_input:
    location = geocode_location(location_input)

    if location:
        latitude = location.latitude
        longitude = location.longitude
        location_name = location.address

        st.success(f"Location found: {location_name}")
        st.write(f"Latitude: **{latitude:.5f}**")
        st.write(f"Longitude: **{longitude:.5f}**")

        map_object = folium.Map(location=[latitude, longitude], zoom_start=15)

        folium.Marker(
            [latitude, longitude],
            popup=location_name,
            tooltip="Vendor Location"
        ).add_to(map_object)

        st_folium(map_object, width=900, height=450)

    else:
        st.error("Location not found. Try a more specific address or landmark.")


# =============================
# Section 2: Forecast Context
# =============================

st.markdown("## 2. Forecast Context")

today = date.today()
tomorrow = today + timedelta(days=1)
one_week_later = today + timedelta(days=7)

predict_range = st.checkbox("Predict for a date range instead of one specific date")

if predict_range:
    col_start, col_end = st.columns(2)

    with col_start:
        start_date = st.date_input(
            "Start date",
            value=tomorrow,
            min_value=today,
            max_value=one_week_later
        )

    with col_end:
        end_date = st.date_input(
            "End date",
            value=one_week_later,
            min_value=today,
            max_value=one_week_later
        )

else:
    single_prediction_date = st.date_input(
        "Prediction date",
        value=tomorrow,
        min_value=today,
        max_value=one_week_later
    )

    start_date = single_prediction_date
    end_date = single_prediction_date


location_type = st.selectbox(
    "Location environment",
    [
        "Beach / tourist area",
        "Campus",
        "Downtown",
        "Office district",
        "Park",
        "Sports area",
        "Residential area",
        "Transit station",
        "Event venue",
        "Other"
    ]
)

st.write(f"Forecast start date: **{start_date}**")
st.write(f"Forecast end date: **{end_date}**")

if start_date > end_date:
    st.error("Start date cannot be after end date.")


# =============================
# Section 3: Historical Sales Data
# =============================

st.markdown("## 3. Historical Sales Data")

st.write(
    "If you have sales data from the same location, upload it here. "
    "The app can use up to the most recent 4 years of data to train a location-specific ML model."
)

history_mode = st.radio(
    "Do you have historical sales data for this location?",
    [
        "No, I am new to this location",
        "Yes, I have historical sales data"
    ]
)

uploaded_file = None
historical_df = None
user_model = None
user_model_mae = None
user_features = None
history_metadata = None
history_available = False

if history_mode == "Yes, I have historical sales data":
    uploaded_file = st.file_uploader(
        "Upload historical sales CSV",
        type=["csv"]
    )

    st.caption("CSV format required: date,sales")

    with st.expander("Show sample CSV format"):
        st.code(
            """date,sales
2023-05-01,120
2023-05-02,135
2023-05-03,128
2023-05-04,150""",
            language="csv"
        )

    if uploaded_file is not None:
        try:
            historical_df = pd.read_csv(uploaded_file)

            user_model, user_model_mae, user_features, error_message, history_metadata = train_user_history_model(
                historical_df
            )

            if error_message:
                st.error(error_message)
            else:
                history_available = True

                st.success("Historical sales data loaded successfully.")

                col_h1, col_h2, col_h3 = st.columns(3)

                with col_h1:
                    st.metric("Rows Used", history_metadata["rows_used"])

                with col_h2:
                    st.metric("Historical Avg Sales", history_metadata["average_sales"])

                with col_h3:
                    if user_model_mae is not None:
                        st.metric("User Model MAE", f"{user_model_mae:.2f}")
                    else:
                        st.metric("User Model MAE", "Not enough rows for test split")

                st.write(
                    f"Date range used: **{history_metadata['earliest_date']}** "
                    f"to **{history_metadata['latest_date']}**"
                )

        except Exception as e:
            st.error(f"Could not read uploaded CSV file: {e}")


# =============================
# Section 4: Recent Sales Data
# =============================

st.markdown("## 4. Recent Sales Data")

if history_available:
    st.write(
        "Historical data was uploaded, but the app still uses recent sales to understand the latest demand trend."
    )
else:
    st.write(
        "Since no historical data was uploaded, the app will rely more on recent sales, rule-based logic, "
        "and the fallback synthetic ML model."
    )

st.write("Enter sales from the past 7 days:")

sales = []

cols = st.columns(7)

for i, col in enumerate(cols):
    with col:
        value = st.number_input(
            f"Day {i + 1}",
            min_value=0,
            value=0,
            key=f"sales_day_{i + 1}"
        )
        sales.append(value)


# =============================
# Section 5: Model Information
# =============================

st.markdown("## 5. Model Information")

if history_available:
    st.success(
        "The app will use a location-specific machine learning model trained on the uploaded historical sales data."
    )

    if user_model_mae is not None:
        st.info(
            f"The uploaded-data ML model has a test MAE of approximately **{user_model_mae:.2f} hot dogs**."
        )
    else:
        st.info(
            "The uploaded-data ML model was trained, but there were not enough rows to create a separate test set."
        )

else:
    st.info(
        f"The app will use a fallback Random Forest model trained on synthetic demand data. "
        f"Its test MAE on synthetic data is approximately **{synthetic_model_mae:.2f} hot dogs**. "
        f"This is useful for new vendors, but real historical data would make predictions more reliable."
    )


# =============================
# Section 6: Generate Recommendation
# =============================

st.markdown("## 6. Recommendation")

if st.button("Generate Recommendation"):

    if latitude is None or longitude is None:
        st.error("Please enter a valid vendor location first.")

    elif start_date > end_date:
        st.error("Please select a valid date range.")

    else:
        weather_data = get_weather_forecast(latitude, longitude, start_date, end_date)

        if weather_data is None:
            st.error("Could not retrieve weather forecast. Please try again later.")

        else:
            daily = weather_data["daily"]

            average_sales = round(sum(sales) / len(sales))
            sales_trend = calculate_sales_trend(sales)

            us_holidays = holidays.US()

            forecast_results = []
            total_rule_based_prep = 0
            total_ml_prep = 0
            total_final_prep = 0

            if history_available:
                ml_source = "the vendor's uploaded historical sales data from this location"
            else:
                ml_source = "a fallback synthetic training dataset because no location-specific history was provided"

            for i in range(len(daily["time"])):
                forecast_date_string = daily["time"][i]
                forecast_date = date.fromisoformat(forecast_date_string)

                month = forecast_date.strftime("%B")
                day = forecast_date.strftime("%A")

                is_holiday = forecast_date in us_holidays
                holiday_name = us_holidays.get(forecast_date, "No major U.S. holiday")

                high_temp = daily["temperature_2m_max"][i]
                low_temp = daily["temperature_2m_min"][i]
                rain_probability = daily["precipitation_probability_max"][i]

                traffic_level, traffic_score = estimate_location_demand_score(
                    location_text=location_input,
                    location_type=location_type,
                    day=day,
                    month=month,
                    is_holiday=is_holiday
                )

                rule_prediction_value = rule_based_prediction(
                    average_sales=average_sales,
                    sales_trend=sales_trend,
                    month=month,
                    day=day,
                    location_type=location_type,
                    traffic_level=traffic_level,
                    traffic_score=traffic_score,
                    is_holiday=is_holiday,
                    high_temp=high_temp,
                    low_temp=low_temp,
                    rain_probability=rain_probability
                )

                if history_available:
                    ml_prediction_value = user_history_prediction(
                        model=user_model,
                        features=user_features,
                        average_sales=average_sales,
                        month=month,
                        day=day,
                        sales_trend=sales_trend
                    )
                else:
                    ml_prediction_value = synthetic_ml_prediction(
                        model=synthetic_model,
                        features=synthetic_features,
                        average_sales=average_sales,
                        month=month,
                        day=day,
                        high_temp=high_temp,
                        low_temp=low_temp,
                        rain_probability=rain_probability,
                        traffic_score=traffic_score,
                        location_type=location_type,
                        is_holiday=is_holiday,
                        sales_trend=sales_trend
                    )

                final_prediction = blended_prediction(
                    rule_prediction_value=rule_prediction_value,
                    ml_prediction_value=ml_prediction_value,
                    history_available=history_available
                )

                total_rule_based_prep += rule_prediction_value
                total_ml_prep += ml_prediction_value
                total_final_prep += final_prediction

                explanation = generate_explanation(
                    average_sales=average_sales,
                    rule_prediction_value=rule_prediction_value,
                    ml_prediction_value=ml_prediction_value,
                    final_prediction=final_prediction,
                    sales_trend=sales_trend,
                    month=month,
                    day=day,
                    location_type=location_type,
                    traffic_level=traffic_level,
                    traffic_score=traffic_score,
                    holiday_name=holiday_name,
                    high_temp=high_temp,
                    low_temp=low_temp,
                    rain_probability=rain_probability,
                    ml_source=ml_source
                )

                forecast_results.append(
                    {
                        "Date": forecast_date_string,
                        "Day": day,
                        "Month": month,
                        "High Temp": f"{high_temp}°F",
                        "Low Temp": f"{low_temp}°F",
                        "Rain Probability": f"{rain_probability}%",
                        "Holiday Status": holiday_name,
                        "Traffic Level": traffic_level,
                        "Traffic Score": traffic_score,
                        "Sales Trend": sales_trend,
                        "Rule-Based Forecast": rule_prediction_value,
                        "ML Forecast": ml_prediction_value,
                        "Final Blended Recommendation": final_prediction,
                        "ML Source": "Uploaded historical data" if history_available else "Synthetic fallback model",
                        "Explanation": explanation
                    }
                )

            st.markdown("### Forecast Summary")

            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric("7-Day Average Sales", average_sales)

            with col2:
                st.metric("Rule-Based Total", total_rule_based_prep)

            with col3:
                st.metric("ML Total", total_ml_prep)

            with col4:
                st.metric("Final Total Prep", total_final_prep)

            st.markdown("### Vendor Location")
            st.write(f"Vendor location: **{location_name}**")
            st.write(f"Location environment: **{location_type}**")

            if history_available:
                st.write("Historical data mode: **Uploaded location-specific sales data**")
            else:
                st.write("Historical data mode: **New vendor / no historical data**")

            st.markdown("### Daily Forecast Recommendations")
            st.dataframe(forecast_results, use_container_width=True)

            if len(forecast_results) == 1:
                st.markdown("### Explanation")
                st.write(forecast_results[0]["Explanation"])

            else:
                st.markdown("### Range Explanation")
                st.write(
                    f"The app generated daily prep recommendations from **{start_date}** to **{end_date}**. "
                    f"Each day has three outputs: a rule-based forecast, an ML forecast, and a final blended recommendation. "
                    f"If historical data is uploaded, the final recommendation uses 30% rule-based logic and 70% uploaded-data ML prediction. "
                    f"If no historical data is uploaded, it uses 40% rule-based logic and 60% synthetic fallback ML prediction. "
                    f"The total recommended prep quantity for this range is **{total_final_prep} hot dogs**."
                )

            st.markdown("### Human Review Note")
            st.warning(
                "This is a decision-support tool, not an automatic ordering system. "
                "Predictions are more reliable when the user uploads historical sales data from the same location. "
                "If the vendor is new to the location, the app can still provide a forecast using weather, location, date context, "
                "recent sales, rule-based logic, and a fallback ML model, but the result should be reviewed more carefully."
            )