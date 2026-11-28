# %%
import os
import torch
import pickle
import numpy as np
from PIL import Image
import torchvision.transforms as T
import lpips
import sys

# --------------------------------------------------
# DEVICE
# --------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------------------------------------------------
# MODEL REGISTRY (HARDCODED)
# --------------------------------------------------

MODEL_PATHS = {

    "potato": {

        "early blight":
        "style_gan/Potato/potato_early_blight_sgan.pkl",

        "late blight":
        "style_gan/Potato/potato_late_blight_sgan.pkl",

        "mosaic":
        "style_gan/Potato/potato_mosaic_sgan.pkl",
    },

    "cotton": {

        "bacterial blight":
        "style_gan/Cotton/cotton_bacterial_blight_sgan.pkl",

        "curl virus":
        "style_gan/Cotton/cotton_curl_virus_sgan.pkl",

        "fussarium wilt":
        "style_gan/Cotton/cotton_fussarium_wilt_sgan.pkl",
    },

    "tea": {

        "heliopeltis":
        "style_gan/Tea/tea_heliopeltis_sgan.pkl",

        "red rust":
        "style_gan/Tea/tea_red_rust_sgan.pkl",

        "red spider":
        "style_gan/Tea/tea_red_spider_sgan.pkl",

        "sunlight scorching":
        "style_gan/Tea/tea_sunlight_scorching_sgan.pkl",

        "thrips":
        "style_gan/Tea/tea_thrips_sgan.pkl"
    }
}

# --------------------------------------------------
# CONFIG
# --------------------------------------------------

IMAGE_SIZE = 128
NUM_CLASSES = 10
STYLE_STRENGTH = 1

OUTPUT_DIR = "inference/final_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------
# IMAGE TRANSFORM
# --------------------------------------------------

transform = T.Compose([
    T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    T.ToTensor(),
    T.Normalize([0.5]*3, [0.5]*3)
])

# --------------------------------------------------
# LPIPS
# --------------------------------------------------

lpips_fn = lpips.LPIPS(net="vgg").to(DEVICE)

# --------------------------------------------------
# LOAD IMAGE
# --------------------------------------------------

def load_image(img_path):

    img = Image.open(img_path).convert("RGB")
    return transform(img).unsqueeze(0).to(DEVICE)

# --------------------------------------------------
# LOAD MODEL BASED ON PLANT + DISEASE
# --------------------------------------------------

def load_model(plant, disease):

    plant = plant.lower()
    disease = disease.lower()

    if plant not in MODEL_PATHS:
        raise ValueError(f"Plant '{plant}' not supported")

    if disease not in MODEL_PATHS[plant]:
        raise ValueError(f"Disease '{disease}' not found for {plant}")

    snapshot_path = MODEL_PATHS[plant][disease]

    print("Loading model:", snapshot_path)

    with open(snapshot_path, "rb") as f:
        G = pickle.load(f)["G_ema"].to(DEVICE).eval()

    print("StyleGAN Loaded")
    print("z_dim:", G.z_dim, "| c_dim:", G.c_dim)

    return G

# --------------------------------------------------
# SEVERITY CONDITION
# --------------------------------------------------

def severity_to_condition(severity_percent, num_classes=10):

    severity_percent = max(10, min(100, severity_percent))

    low = severity_percent // 10 - 1
    high = min(low + 1, num_classes - 1)

    alpha = (severity_percent % 10) / 10.0

    c = torch.zeros([1, num_classes], device=DEVICE)

    c[0, low] = 1 - alpha
    c[0, high] = alpha

    return c

# --------------------------------------------------
# IMAGE INVERSION
# --------------------------------------------------

def invert_image(
    img_tensor,
    G,
    c_ref,
    steps=800,
    lr=0.01,
    lpips_weight=0.5
):

    z_init = torch.randn([1, G.z_dim], device=DEVICE)

    with torch.no_grad():
        w_init = G.mapping(z_init, c_ref)

    w_opt = w_init.clone().detach().requires_grad_(True)

    optimizer = torch.optim.Adam([w_opt], lr=lr)

    for step in range(steps):

        optimizer.zero_grad()

        synth = G.synthesis(w_opt)

        loss_l2 = ((synth - img_tensor) ** 2).mean()
        loss_lp = lpips_fn(synth, img_tensor).mean()

        loss = loss_l2 + lpips_weight * loss_lp

        loss.backward()
        optimizer.step()

        if step % 100 == 0:
            print(f"Inversion step {step} | Loss: {loss.item():.4f}")

    return w_opt.detach()

# --------------------------------------------------
# APPLY SEVERITY
# --------------------------------------------------

def apply_severity(img_path, severity_percent, G):

    img_tensor = load_image(img_path)

    # reference severity for inversion
    c_ref = severity_to_condition(50)

    print("Inverting image...")

    w_real = invert_image(img_tensor, G, c_ref)

    c_sev = severity_to_condition(severity_percent)

    z_ref = torch.randn([1, G.z_dim], device=DEVICE)

    with torch.no_grad():

        w_sev = G.mapping(z_ref, c_sev)

        w_final = (1 - STYLE_STRENGTH) * w_real + STYLE_STRENGTH * w_sev

        img_out = G.synthesis(w_final)

    img_out = (img_out.clamp(-1,1) + 1) / 2

    img_np = (
        img_out[0]
        .permute(1,2,0)
        .cpu()
        .numpy() * 255
    ).astype(np.uint8)

    return Image.fromarray(img_np)

# --------------------------------------------------
# MAIN PIPELINE
# --------------------------------------------------

def gen_style_gan(plant, disease, image_path, severity):

    print("\n--- Running Pipeline ---")

    print("Plant:", plant)
    print("Disease:", disease)
    print("Severity:", severity)

    G = load_model(plant, disease)

    result = apply_severity(
        image_path,
        severity,
        G
    )

    out_path = f"{OUTPUT_DIR}/output.png"

    result.save(out_path)

    print("Output saved:", out_path)


if __name__ == "__main__":

    image_path = sys.argv[1]
    plant = sys.argv[2]
    disease = sys.argv[3]
    severity = int(sys.argv[4])

    gen_style_gan(
        plant,
        disease,
        image_path,
        severity
    )

