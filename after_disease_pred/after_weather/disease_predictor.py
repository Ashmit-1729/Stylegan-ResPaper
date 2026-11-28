import pandas as pd
import numpy as np


# --------------------------------------------------
# 1. Load Dataset Once
# --------------------------------------------------

df = pd.read_excel("after_weather/Percentage_Plant_Data.xlsx")


# --------------------------------------------------
# 2. Convert Range Values to Numeric Midpoints
# --------------------------------------------------

def parse_value(value):
    """
    Converts values like:
    10-15 → 12.5
    10 → 10
    """

    if pd.isna(value):
        return np.nan

    value = str(value).strip()
    value = value.replace("–", "-").replace("—", "-")
    value = value.replace(" ", "")

    if "-" in value:
        low, high = value.split("-")
        return (float(low) + float(high)) / 2

    return float(value)


# --------------------------------------------------
# 3. Main Disease Prediction Function
# --------------------------------------------------

def predict_disease(plant, disease, weather_data):

    # --------------------------------------------------
    # Filter dataset by plant + disease
    # --------------------------------------------------

    filtered_df = df[
        (df["plant"].str.lower() == plant.lower()) &
        (df["disease"].str.lower() == disease.lower())
    ]

    if filtered_df.empty:
        return "No matching Plant/Disease found."

    # --------------------------------------------------
    # Build dataset feature vectors
    # --------------------------------------------------

    dataset_vectors = []
    percentages = []

    for _, row in filtered_df.iterrows():

        vector = [
            parse_value(row["temp_min"]),
            parse_value(row["temp_max"]),
            parse_value(row["relative_humidity"]),
            parse_value(row["rainfall"]),
            parse_value(row["sunshine"]),
            parse_value(row["wind_speed"])
        ]

        dataset_vectors.append(vector)
        percentages.append(row["percentage"])

    dataset_vectors = np.array(dataset_vectors, dtype=float)

    # --------------------------------------------------
    # Convert input weather to vector
    # --------------------------------------------------

    input_vector = np.array([
        weather_data["temp_min"],
        weather_data["temp_max"],
        weather_data["relative_humidity"],
        weather_data["rainfall"],
        weather_data["sunshine"],
        weather_data["wind_speed"]
    ], dtype=float)

    # --------------------------------------------------
    # Normalize features (Min-Max Scaling)
    # --------------------------------------------------

    combined = np.vstack([dataset_vectors, input_vector])

    min_vals = np.min(combined, axis=0)
    max_vals = np.max(combined, axis=0)

    dataset_scaled = (dataset_vectors - min_vals) / (max_vals - min_vals + 1e-8)
    input_scaled = (input_vector - min_vals) / (max_vals - min_vals + 1e-8)

    # --------------------------------------------------
    # Compute similarity (Euclidean distance)
    # --------------------------------------------------

    distances = np.linalg.norm(dataset_scaled - input_scaled, axis=1)

    best_match_index = np.argmin(distances)

    return percentages[best_match_index]