"""Generates test images + data/labels.csv.  Run from the project root."""
import csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from skimage import data

os.makedirs("data/charts", exist_ok=True)
os.makedirs("data/non_charts", exist_ok=True)
rows = []  # (filename relative to data/, label)
rng = np.random.default_rng(0)

# ---------- 1. Synthetic CHARTS (positives) ----------
palettes = {
    "badrg": ["#d62728", "#2ca02c", "#ff7f0e"],     # red/green: the problem case
    "okabe": ["#E69F00", "#56B4E9", "#009E73"],
    "dark":  ["#1f77b4", "#ff7f0e", "#9467bd"],
}
for pname, cols in palettes.items():
    x = np.arange(10)
    # line chart
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, c in enumerate(cols):
        ax.plot(x, rng.random(10).cumsum() + i, color=c, label=f"Cat {i+1}")
    ax.legend(); ax.set_title("Line"); ax.grid(True)
    fig.savefig(f"data/charts/line_{pname}.png", dpi=100); plt.close(fig)
    rows.append((f"charts/line_{pname}.png", "chart"))

    # bar chart
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["A", "B", "C"], rng.integers(3, 10, 3), color=cols)
    ax.set_title("Bar")
    fig.savefig(f"data/charts/bar_{pname}.png", dpi=100); plt.close(fig)
    rows.append((f"charts/bar_{pname}.png", "chart"))

    # scatter
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, c in enumerate(cols):
        ax.scatter(rng.normal(i, 0.6, 40), rng.normal(i, 0.6, 40), color=c, label=f"G{i+1}")
    ax.legend()
    fig.savefig(f"data/charts/scatter_{pname}.png", dpi=100); plt.close(fig)
    rows.append((f"charts/scatter_{pname}.png", "chart"))

    # pie (no axes: important edge case)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.pie([40, 35, 25], colors=cols, labels=["A", "B", "C"])
    fig.savefig(f"data/charts/pie_{pname}.png", dpi=100); plt.close(fig)
    rows.append((f"charts/pie_{pname}.png", "chart"))

# ---------- 2. Easy NEGATIVES: photos ----------
photos = {
    "astronaut": data.astronaut(), "coffee": data.coffee(), "cat": data.chelsea(),
    "rocket": data.rocket(), "brick": data.brick(), "grass": data.grass(),
    "gravel": data.gravel(), "camera": data.camera(), "moon": data.moon(),
}
for name, arr in photos.items():
    img = Image.fromarray(arr).convert("RGB")
    img.save(f"data/non_charts/{name}.png")
    rows.append((f"non_charts/{name}.png", "non_chart"))

# ---------- 3. Hard NEGATIVES: flat / synthetic but NOT charts ----------
def save(img, name):
    img.save(f"data/non_charts/{name}.png")
    rows.append((f"non_charts/{name}.png", "non_chart"))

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

# ---------- 4. Write labels.csv ----------
with open("data/labels.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["filename", "label"]); w.writerows(rows)
print(f"{len(rows)} images written, labels in data/labels.csv")