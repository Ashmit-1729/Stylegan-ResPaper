import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image


# --------------------------------
# DEVICE
# --------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------
# MODEL PATHS
# --------------------------------

MODEL_PATHS = {

    "Potato": {
        "Early Blight": "disease_percentage/Potato/potato_early_blight.pth",
        "Late Blight": "disease_percentage/Potato/potato_late_blight.pth",
        "Mosaic": "disease_percentage/Potato/potato_mosaic.pth"
    },

    "Tea": {
        "Thrips": "disease_percentage/Tea/tea_Thrips.pth",
        "Red Spider": "disease_percentage/Tea/tea_Red_Spider.pth",
        "Red Rust": "disease_percentage/Tea/tea_Red_Rust.pth",
        "Sunlight Scorching": "disease_percentage/Tea/tea_Sunlight_scorching.pth",
        "Heliopeltis": "disease_percentage/Tea/tea_Heliopeltis.pth"
    },

    "Cotton": {
        "Bacterial Blight": "disease_percentage/Cotton/cotton_bacterial_blight.pth",
        "Curl Virus": "disease_percentage/Cotton/cotton_curl_virus.pth",
        "Fussarium Wilt": "disease_percentage/Cotton/cotton_fussarium_wilt.pth"
    }
}


# --------------------------------
# TRANSFORM (same as training)
# --------------------------------

transform = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor(),
    transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])
])


# --------------------------------
# MODEL LOADER
# --------------------------------

def load_model(model_path):

    model = models.mobilenet_v2(pretrained=False)

    model.classifier[1] = nn.Linear(model.last_channel, 10)

    model.load_state_dict(torch.load(model_path, map_location=DEVICE))

    model = model.to(DEVICE)
    model.eval()

    return model


# --------------------------------
# PREDICT FUNCTION
# --------------------------------

def predict_disease_percentage(image_path, plant, disease):

    # Get model path
    model_path = MODEL_PATHS[plant][disease]

    # Load model
    model = load_model(model_path)

    # Load image
    image = Image.open(image_path).convert("RGB")

    # Transform
    img = transform(image).unsqueeze(0).to(DEVICE)

    # Predict
    with torch.no_grad():

        output = model(img)

        predicted_class = torch.argmax(output, dim=1).item()

    # Convert class → percentage
    percentage = (predicted_class+1) * 10

    return percentage