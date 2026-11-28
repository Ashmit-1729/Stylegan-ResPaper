import pandas as pd
import numpy as np
import tensorflow as tf
import requests
import joblib

from datetime import datetime, timedelta
from tensorflow.keras.models import load_model


# --------------------------------------------------
# 1️⃣ Plant Configuration
# --------------------------------------------------

PLANT_CONFIG = {

    "Potato": {
        "model": "weather_models/weather_lstm_model_potato.keras",
        "scaler": "weather_models/weather_scaler_for_potato.pkl",
        "lat": 27.0,
        "lon": 79.5
    },

    "Cotton": {
        "model": "weather_models/weather_lstm_model_cotton.keras",
        "scaler": "weather_models/weather_scaler_for_cotton.pkl",
        "lat": 22.3,
        "lon": 71.2
    },

    "Tea": {
        "model": "weather_models/weather_lstm_model_tea.keras",
        "scaler": "weather_models/weather_scaler_for_tea.pkl",
        "lat": 26.78,
        "lon": 94.2
    }
}


# --------------------------------------------------
# 2️⃣ Fetch Weather Function
# --------------------------------------------------

def fetch_weather_data(latitude, longitude):

    end_date = datetime.today().date()
    start_date = end_date - timedelta(days=90)

    url = (
        f"https://archive-api.open-meteo.com/v1/archive?"
        f"latitude={latitude}&longitude={longitude}&"
        f"start_date={start_date}&end_date={end_date}&"
        f"daily=temperature_2m_mean,temperature_2m_max,temperature_2m_min,"
        f"sunshine_duration,cloud_cover_mean,dew_point_2m_mean,"
        f"relative_humidity_2m_mean,surface_pressure_mean,"
        f"wind_direction_10m_dominant,wind_speed_10m_max,rain_sum"
    )

    response = requests.get(url)

    if response.status_code == 200:
        return response.json()
    else:
        raise Exception("API Error")


# --------------------------------------------------
# 3️⃣ Column Mapping
# --------------------------------------------------

column_mapping = {
    "temperature_2m_min": "temperature_2m_min (°C)",
    "temperature_2m_max": "temperature_2m_max (°C)",
    "rain_sum": "rain_sum (mm)",
    "sunshine_duration": "sunshine_duration (s)",
    "wind_speed_10m_max": "wind_speed_10m_max (km/h)",
    "relative_humidity_2m_mean": "relative_humidity_2m_mean (%)",
    "surface_pressure_mean": "surface_pressure_mean (hPa)",
    "cloud_cover_mean": "cloud_cover_mean (%)",
    "dew_point_2m_mean": "dew_point_2m_mean (°C)"
}


# --------------------------------------------------
# 4️⃣ MAIN FUNCTION
# --------------------------------------------------

def predict_weather_for_plant(plant_name):

    if plant_name not in PLANT_CONFIG:
        raise ValueError("Invalid plant name")

    config = PLANT_CONFIG[plant_name]

    model = load_model(config["model"], compile=False)
    scaler = joblib.load(config["scaler"])

    feature_columns = joblib.load("weather_models/feature_columns.pkl")
    target_columns = joblib.load("weather_models/target_columns.pkl")

    print(f"{plant_name} model loaded.")

    # Fetch data
    data = fetch_weather_data(config["lat"], config["lon"])
    new_data = pd.DataFrame(data["daily"])
    new_data["time"] = pd.to_datetime(new_data["time"])

    new_data.rename(columns=column_mapping, inplace=True)
    new_data = new_data.sort_values("time")

    history_df = new_data.copy()
    future_predictions = []

    # --------------------------------------------------
    # 🔁 7 DAY RECURSIVE LOOP
    # --------------------------------------------------

    for step in range(7):

        recent_90 = history_df.tail(90).copy()

        # Feature engineering
        recent_90["day_of_year"] = recent_90["time"].dt.dayofyear

        recent_90["day_sin"] = np.sin(2*np.pi*recent_90["day_of_year"]/365)
        recent_90["day_cos"] = np.cos(2*np.pi*recent_90["day_of_year"]/365)

        recent_90["rain_sum (mm)"] = np.log1p(recent_90["rain_sum (mm)"])

        recent_90["humidity_temp_interaction"] = (
            recent_90["relative_humidity_2m_mean (%)"] *
            recent_90["temperature_2m_max (°C)"]
        )

        recent_90 = recent_90[feature_columns]

        # Scale
        scaled_data = scaler.transform(recent_90)
        scaled_input = scaled_data.reshape(1, 90, len(feature_columns))

        # Predict
        prediction = model.predict(scaled_input, verbose=0)[0]

        # Inverse transform
        temp = np.zeros((1, len(feature_columns)))

        for i, col in enumerate(target_columns):
            idx = feature_columns.index(col)
            temp[0, idx] = prediction[i]

        inv_pred = scaler.inverse_transform(temp)

        # Reverse log rain
        rain_idx = feature_columns.index("rain_sum (mm)")
        inv_pred[0, rain_idx] = np.expm1(inv_pred[0, rain_idx])

        # -------------------------------
        # CREATE NEW ROW
        # -------------------------------

        new_row = {}

        # 1️⃣ Predicted values
        for col in target_columns:
            idx = feature_columns.index(col)
            new_row[col] = inv_pred[0, idx]

        # 2️⃣ Rolling mean for remaining columns
        last_90 = history_df.tail(90)

        for col in feature_columns:
            if col not in target_columns and col not in [
                "day_sin", "day_cos", "humidity_temp_interaction"
            ]:
                new_row[col] = last_90[col].mean()

        # 3️⃣ Date
        last_date = history_df.iloc[-1]["time"]
        new_date = last_date + timedelta(days=1)
        new_row["time"] = new_date

        # 4️⃣ Derived features
        day_of_year = new_date.timetuple().tm_yday

        new_row["day_sin"] = np.sin(2*np.pi*day_of_year/365)
        new_row["day_cos"] = np.cos(2*np.pi*day_of_year/365)

        new_row["humidity_temp_interaction"] = (
            new_row["relative_humidity_2m_mean (%)"] *
            new_row["temperature_2m_max (°C)"]
        )

        # Append
        history_df = pd.concat([history_df, pd.DataFrame([new_row])], ignore_index=True)

        future_predictions.append(new_row)

    # --------------------------------------------------
    # OUTPUT FORMAT
    # --------------------------------------------------

    final_output = []

    for day in future_predictions:
        final_output.append({
            "date": str(day["time"].date()),
            "temp_min": float(day["temperature_2m_min (°C)"]),
            "temp_max": float(day["temperature_2m_max (°C)"]),
            "relative_humidity": float(day["relative_humidity_2m_mean (%)"]),
            "rainfall": float(day["rain_sum (mm)"]),
            "sunshine": float(day["sunshine_duration (s)"]) / 3600,
            "wind_speed": float(day["wind_speed_10m_max (km/h)"])
        })

    return final_output[-1]