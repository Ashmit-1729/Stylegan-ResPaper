import pandas as pd
import numpy as np
import tensorflow as tf
import requests
import joblib

from datetime import datetime, timedelta
from sklearn.preprocessing import MinMaxScaler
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

def predict_weather_for_plant(plant_name):

    # --------------------------------------------------
    # 2️⃣ Get Plant Input
    # --------------------------------------------------

    if plant_name not in PLANT_CONFIG:
        raise ValueError("Invalid plant name")

    config = PLANT_CONFIG[plant_name]


    # --------------------------------------------------
    # 3️⃣ Load Model + Scaler
    # --------------------------------------------------

    model = load_model(config["model"], compile=False)
    scaler = joblib.load(config["scaler"])

    feature_columns = joblib.load("weather_models/feature_columns.pkl")
    target_columns = joblib.load("weather_models/target_columns.pkl")

    print(f"{plant_name} model and scaler loaded successfully.")

    
    # --------------------------------------------------
    # 4️⃣ Weather Fetch Function
    # --------------------------------------------------

    def fetch_weather_data(latitude, longitude):

        end_date = datetime.today().date()
        start_date = end_date - timedelta(days=90)

        start_date_str = start_date.strftime("%Y-%m-%d")
        end_date_str = end_date.strftime("%Y-%m-%d")

        url = (
            f"https://archive-api.open-meteo.com/v1/archive?"
            f"latitude={latitude}&"
            f"longitude={longitude}&"
            f"start_date={start_date_str}&"
            f"end_date={end_date_str}&"
            f"daily=temperature_2m_mean,"
            f"temperature_2m_max,"
            f"temperature_2m_min,"
            f"sunshine_duration,"
            f"cloud_cover_mean,"
            f"dew_point_2m_mean,"
            f"relative_humidity_2m_mean,"
            f"surface_pressure_mean,"
            f"wind_direction_10m_dominant,"
            f"wind_speed_10m_max,"
            f"rain_sum"
        )

        response = requests.get(url)

        if response.status_code == 200:
            return response.json()
        else:
            print("API Error:", response.status_code)
            return None


    
    # --------------------------------------------------
    # 5️⃣ Fetch Weather
    # --------------------------------------------------

    latitude_input = config["lat"]
    longitude_input = config["lon"]

    data = fetch_weather_data(latitude_input, longitude_input)

    if data is None:
        raise Exception("Weather data fetch failed")


    new_data = pd.DataFrame(data["daily"])
    new_data["time"] = pd.to_datetime(new_data["time"])


    
    # --------------------------------------------------
    # 6️⃣ Rename Columns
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

    new_data.rename(columns=column_mapping, inplace=True)

    
    # --------------------------------------------------
    # 7️⃣ Feature Engineering
    # --------------------------------------------------

    new_data = new_data.sort_values("time")
    recent_90 = new_data.tail(90).copy()


    recent_90["day_of_year"] = recent_90["time"].dt.dayofyear

    recent_90["day_sin"] = np.sin(2*np.pi*recent_90["day_of_year"]/365)
    recent_90["day_cos"] = np.cos(2*np.pi*recent_90["day_of_year"]/365)

    recent_90["rain_sum (mm)"] = np.log1p(recent_90["rain_sum (mm)"])

    recent_90["humidity_temp_interaction"] = (
        recent_90["relative_humidity_2m_mean (%)"] *
        recent_90["temperature_2m_max (°C)"]
    )

    recent_90 = recent_90[feature_columns]

    
    # --------------------------------------------------
    # 8️⃣ Scaling
    # --------------------------------------------------

    scaled_data = scaler.transform(recent_90)

    scaled_input = scaled_data.reshape(1, 90, len(feature_columns))

    
    # --------------------------------------------------
    # 9️⃣ Prediction
    # --------------------------------------------------

    prediction = model.predict(scaled_input)

    
    # --------------------------------------------------
    # 🔟 Inverse Scaling
    # --------------------------------------------------

    temp = np.zeros((1, len(feature_columns)))

    for i, col in enumerate(target_columns):
        idx = feature_columns.index(col)
        temp[0, idx] = prediction[0, i]

    inv_pred = scaler.inverse_transform(temp)


    rain_idx = feature_columns.index("rain_sum (mm)")
    inv_pred[0, rain_idx] = np.expm1(inv_pred[0, rain_idx])

    
    # --------------------------------------------------
    # 11️⃣ Output (formatted for disease predictor)
    # --------------------------------------------------

    weather_output = {}

    weather_output["temp_min"] = float(inv_pred[0, feature_columns.index("temperature_2m_min (°C)")])

    weather_output["temp_max"] = float(inv_pred[0, feature_columns.index("temperature_2m_max (°C)")])

    weather_output["relative_humidity"] = float(
        inv_pred[0, feature_columns.index("relative_humidity_2m_mean (%)")]
    )

    weather_output["rainfall"] = float(
        inv_pred[0, feature_columns.index("rain_sum (mm)")]
    )

    # convert seconds → hours because disease model expects hours
    weather_output["sunshine"] = float(
        inv_pred[0, feature_columns.index("sunshine_duration (s)")]
    ) / 3600

    weather_output["wind_speed"] = float(
        inv_pred[0, feature_columns.index("wind_speed_10m_max (km/h)")]
    )

    return weather_output


