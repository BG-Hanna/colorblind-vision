"""Generates the NON-chart test images in data/non_charts/ (photos + flat non-charts).
Run from the project root. Charts now come from evaluation/generate_corpus.py."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from skimage import data

os.makedirs("data/non_charts", exist_ok=True)
rng = np.random.default_rng(0)

# ---------- 2. Easy NEGATIVES: photos ----------
photos = {
    "astronaut": data.astronaut(), "coffee": data.coffee(), "cat": data.chelsea(),
    "rocket": data.rocket(), "brick": data.brick(), "grass": data.grass(),
    "gravel": data.gravel(), "camera": data.camera(), "moon": data.moon(),
}
for name, arr in photos.items():
    img = Image.fromarray(arr).convert("RGB")
    img.save(f"data/non_charts/{name}.png")

# ---------- 3. Hard NEGATIVES: flat / synthetic but NOT charts ----------
def save(img, name):
    img.save(f"data/non_charts/{name}.png")

# flat logo
img = Image.new("RGB", (400, 400), "white"); d = ImageDraw.Draw(img)
d.ellipse((80, 80, 320, 320), fill="#e63946"); d.rectangle((160, 160, 240, 240), fill="#1d3557")
save(img, "logo_flat")

# text screenshot
img = Image.new("RGB", (600, 400), "white"); d = ImageDraw.Draw(img)
for i in range(12):
    d.text((20, 20 + i * 30), "Lorem ipsum dolor sit amet, consectetur adipiscing elit", fill="black")
save(img, "text_screenshot")

# cartoon-like flat illustration
img = Image.new("RGB", (500, 400), "#87ceeb"); d = ImageDraw.Draw(img)
d.rectangle((0, 280, 500, 400), fill="#4caf50"); d.ellipse((380, 30, 460, 110), fill="#ffeb3b")
d.rectangle((150, 180, 300, 280), fill="#8d6e63"); d.polygon([(130, 180), (225, 110), (320, 180)], fill="#b71c1c")
save(img, "cartoon_house")

# flowchart (box-and-arrow diagram)
img = Image.new("RGB", (600, 300), "white"); d = ImageDraw.Draw(img)
for x in (30, 230, 430):
    d.rectangle((x, 100, x + 140, 180), outline="black", width=3)
d.line((170, 140, 230, 140), fill="black", width=3); d.line((370, 140, 430, 140), fill="black", width=3)
save(img, "flowchart")

# gradient (like a heatmap/map: tough case)
grad = np.tile(np.linspace(0, 255, 400), (300, 1)).astype(np.uint8)
save(Image.fromarray(np.stack([grad, 255 - grad, np.full_like(grad, 128)], -1)), "gradient")