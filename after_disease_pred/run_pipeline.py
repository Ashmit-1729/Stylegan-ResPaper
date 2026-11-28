import sys
import subprocess

from identify_plant.predict_plant import predict_plant_and_disease
from weather_models.weather_predictor import predict_weather_for_plant
from after_weather.disease_predictor import predict_disease
from disease_percentage.get_disease_percentage import predict_disease_percentage


def main():

    # ---------------------------------------
    # Check Inputs
    # ---------------------------------------

    if len(sys.argv) < 2:
        print("Usage: python run_pipeline.py <image_path>")
        return

    image_path = sys.argv[1]

    # ---------------------------------------
    # STEP 0 : Plant + Disease Identification
    # ---------------------------------------

    print("\nRunning Plant + Disease Identification Model...\n")

    result = predict_plant_and_disease(image_path)

    plant = result["plant"]
    disease = result["disease"]

    print("\nPrediction Result")
    print("---------------------")
    print("Plant  :", plant)
    print("Disease:", disease)
    print("Plant Confidence :", round(result["plant_confidence"], 3))
    print("Disease Confidence :", round(result["disease_confidence"], 3))

    if disease.lower() == "healthy":
        print("Pipeline stopped because the plant is healthy")
        return

    # ---------------------------------------
    # USER CONFIRMATION
    # ---------------------------------------

    user_input = input("\nProceed with this prediction? (y/n): ")

    if user_input.lower() != "y":
        print("\nPipeline stopped by user.")
        return


    # ---------------------------------------
    # STEP 1 : CNN Disease Percentage
    # ---------------------------------------

    print("\nRunning CNN Disease Percentage Model...\n")

    current_percentage = predict_disease_percentage(
        image_path,
        plant,
        disease
    )

    print(f"Current Disease Percentage = {current_percentage}%\n")


    # ---------------------------------------
    # STEP 2 : Weather Prediction
    # ---------------------------------------

    print("Running Weather Model...\n")

    weather = predict_weather_for_plant(plant)

    print("Predicted Weather:")

    for k, v in weather.items():
        print(k, ":", round(v, 3))


    # ---------------------------------------
    # STEP 3 : Disease Progression Model
    # ---------------------------------------

    print("\nRunning Disease Progression Model...\n")

    future_percentage = predict_disease(
        plant,
        disease,
        weather
    )

    print(f"\nFuture Disease Risk for {plant} ({disease}) = {future_percentage}%\n")


    # ---------------------------------------
    # STEP 4 : GAN Visualization
    # ---------------------------------------

    if future_percentage > current_percentage:

        print("\nFuture disease is worse than current.")
        print("Running StyleGAN to visualize disease progression...\n")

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

    else:

        print("\nDisease is not predicted to worsen.")
        print("Skipping GAN visualization.")


if __name__ == "__main__":
    main()