import sys
import subprocess

from weather_models.weather_predictor import predict_weather_for_plant
from after_weather.disease_predictor import predict_disease
from disease_percentage.get_disease_percentage import predict_disease_percentage


def main():

    # ---------------------------------------
    # Check Inputs
    # ---------------------------------------

    if len(sys.argv) < 4:
        print("Usage: python run_pipeline.py <image_path> <plant> <disease>")
        return

    image_path = sys.argv[1]
    plant = sys.argv[2]
    disease = sys.argv[3]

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