import streamlit as st
import tempfile
import subprocess
from PIL import Image

from identify_plant.predict_plant import predict_disease_from_name
from weather_models.weather_predictor import predict_weather_for_plant
from after_weather.disease_predictor import predict_disease
from disease_percentage.get_disease_percentage import predict_disease_percentage


# -------------------------
# DISEASE SUGGESTION FILES
# -------------------------

DISEASE_SUGGESTIONS = {
    "Early Blight": "suggestions/early_blight.md",
    "Late Blight": "suggestions/late_blight.md",
    "Mosaic": "suggestions/mosaic.md",
    "Heliopeltis": "suggestions/heliopeltis.md",
    "Sunlight Scorching": "suggestions/sunlight_scorching.md",
    "Red Spider": "suggestions/red_spider.md",
    "Red Rust": "suggestions/red_rust.md",
    "Thrips": "suggestions/thrips.md",
    "Curl Virus": "suggestions/curl.md",
    "Bacterial Blight": "suggestions/bacterial_blight.md",
    "Fussarium Wilt": "suggestions/fussarium_wilt.md",
}


st.set_page_config(
    page_title="Plant Disease Progression System",
    layout="centered"
)

st.title("Plant Disease Progression Prediction System")

st.write("Step 1: Select Plant Type")

# -------------------------
# PLANT SELECTION DROPDOWN
# -------------------------

plant_name = st.selectbox(
    "Select Plant Type",
    ["Potato", "Tea", "Cotton"]
)

st.write("Step 2: Upload Plant Leaf Image")

st.divider()

# -------------------------
# SESSION STATE VARIABLES
# -------------------------

if "analysis_started" not in st.session_state:
    st.session_state.analysis_started = False

if "analysis_confirmed" not in st.session_state:
    st.session_state.analysis_confirmed = False

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None


# -------------------------
# IMAGE UPLOAD
# -------------------------

uploaded_file = st.file_uploader(
    "Upload Leaf Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    temp_file = tempfile.NamedTemporaryFile(delete=False)
    temp_file.write(uploaded_file.read())
    temp_file.close()
    image_path = temp_file.name

    img = Image.open(uploaded_file)
    img = img.resize((128, 128))
    st.image(img, caption="Uploaded Leaf Image")

    st.divider()

    # -------------------------
    # START ANALYSIS BUTTON
    # -------------------------

    if st.button("Start Analysis"):

        st.session_state.analysis_started = True
        st.session_state.analysis_confirmed = False

        # -------------------------
        # NEW FUNCTION CALL
        # -------------------------
        result = predict_disease_from_name(image_path, plant_name)

        st.session_state.prediction_result = result

    # -------------------------
    # STEP 1
    # -------------------------

    if st.session_state.analysis_started:

        result = st.session_state.prediction_result

        plant = result["plant"]
        disease = result["disease"]

        st.subheader("Step 1 : Plant & Disease Identification")

        st.success(f"Plant Selected : {plant}")
        st.success(f"Disease Detected : {disease}")

        if disease.lower() == "healthy":
            st.success("The plant is healthy. No further analysis required.")
            st.stop()

        st.warning("Disease detected in the plant.")

        col1, col2 = st.columns(2)

        with col1:
            if st.button("Continue Analysis"):
                st.session_state.analysis_confirmed = True

        with col2:
            if st.button("Stop Pipeline"):
                st.warning("Pipeline stopped by user.")
                st.stop()

    # -------------------------
    # STEP 2 ONWARDS
    # -------------------------

    if st.session_state.analysis_confirmed:

        result = st.session_state.prediction_result
        plant = result["plant"]
        disease = result["disease"]

        st.subheader("Step 2 : Current Disease Severity")

        current_percentage = predict_disease_percentage(
            image_path,
            plant,
            disease
        )

        st.progress(int(current_percentage) / 100)
        st.info(f"{current_percentage}% of the leaf is infected")

        # -------------------------
        # STEP 3 WEATHER
        # -------------------------

        st.subheader("Step 3 : Weather Prediction")

        weather = predict_weather_for_plant(plant)

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Temp Min (°C)", round(weather["temp_min"], 2))

        with col2:
            st.metric("Temp Max (°C)", round(weather["temp_max"], 2))

        with col3:
            st.metric("Humidity (%)", round(weather["relative_humidity"], 2))

        with col4:
            st.metric("Rainfall (mm)", round(weather["rainfall"], 2))

        # -------------------------
        # STEP 4 PROGRESSION
        # -------------------------

        st.subheader("Step 4 : Disease Progression Prediction")

        future_percentage = predict_disease(
            plant,
            disease,
            weather
        )

        st.progress(int(future_percentage) / 100)
        st.warning(f"Future Disease Risk : {future_percentage}%")

        # -------------------------
        # STEP 5 GAN
        # -------------------------

        st.subheader("Step 5 : Disease Visualization (GAN)")

        if future_percentage > current_percentage:

            st.error("Disease expected to worsen. Generating future leaf image...")

            subprocess.run([
                "conda",
                "run",
                "-n",
                "stylegan_leaf",
                "python",
                "style_gan/run_stylegan.py",
                image_path,
                plant,
                disease,
                str(int(future_percentage))
            ])

            st.success("GAN visualization generated.")

            col1, col2 = st.columns(2)

            with col1:
                st.write("Original Leaf")
                st.image(image_path)

            with col2:
                st.write("Predicted Future Leaf")

                gan_output = "inference/final_output/output.png"

                try:
                    st.image(gan_output)
                except:
                    st.warning("GAN output image not found.")

            # -------------------------
            # STEP 6 : SUGGESTIONS
            # -------------------------

            st.subheader("Step 6 : Treatment & Prevention Suggestions")

            if disease in DISEASE_SUGGESTIONS:

                suggestion_file = DISEASE_SUGGESTIONS[disease]

                try:
                    with open(suggestion_file, "r", encoding="utf-8") as f:
                        content = f.read()

                    st.markdown(content)

                except:
                    st.warning("Suggestion file could not be loaded.")

            else:

                st.warning("No suggestions available for this disease.")

        else:
            st.success("Disease is not predicted to worsen.")