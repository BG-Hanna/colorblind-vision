"""Synthetic figures with a known ground truth, used by the tests.

Every generator is deterministic so that a failing test is always reproducible.
Ground truth is stated in each docstring: the number of categories we put in.
"""

import colorsys
import io

import numpy as np
from PIL import Image, ImageDraw

# Okabe & Ito (2008), the colour-blind-safe reference palette.
OKABE_ITO = [
    (230, 159, 0), (86, 180, 233), (0, 158, 115), (240, 228, 66),
    (0, 114, 178), (213, 94, 0), (204, 121, 167),
]

# Viridis-like control colours (dark purple -> teal -> yellow).
SEQUENTIAL_STOPS = [(68, 1, 84), (59, 82, 139), (33, 145, 140), (94, 201, 98), (253, 231, 37)]


def blank(height: int = 400, width: int = 400, background=(255, 255, 255)) -> np.ndarray:
    return np.full((height, width, 3), background, dtype=np.uint8)


def bar_chart(colours, height: int = 400, width: int = 400, axes: bool = True) -> np.ndarray:
    """Vertical bars, one per colour, on a white background.

    Ground truth: len(colours) categories. Black axes are optional (feature F4).
    """
    image = blank(height, width)
    left = int(0.15 * width)
    base = int(0.9 * height)
    slot = (width - left - 20) / len(colours)
    bar_width = int(slot * 0.7)
    for i, colour in enumerate(colours):
        bar_height = int((0.5 + 0.4 * ((i * 37) % 10) / 10) * (base - 20))
        x0 = left + int(i * slot) + int((slot - bar_width) / 2)
        image[base - bar_height:base, x0:x0 + bar_width] = colour
    if axes:
        image[int(0.1 * height):base + 2, left - 2:left] = 0  # vertical axis
        image[base:base + 2, left:width - 20] = 0  # horizontal axis
    return image


def random_noise(seed: int = 0, size: int = 400) -> np.ndarray:
    """Uniform random pixels: a stand-in for a photograph with no flat regions."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)


def colourbar_heatmap(height: int = 400, width: int = 400) -> np.ndarray:
    """White page with a horizontal sequential gradient strip across its middle.

    Ground truth: a continuous colourmap (many chained colours, not categories).
    """
    image = blank(height, width)
    stops = np.array(SEQUENTIAL_STOPS, dtype=float)
    strip_width = int(0.6 * width)
    x0 = int(0.2 * width)
    positions = np.linspace(0, len(stops) - 1, strip_width)
    row = np.empty((strip_width, 3))
    for channel in range(3):
        row[:, channel] = np.interp(positions, np.arange(len(stops)), stops[:, channel])
    image[int(0.4 * height):int(0.6 * height), x0:x0 + strip_width] = row.round().astype(np.uint8)
    return image


def hue_wheel(n: int) -> list:
    """n saturated colours evenly spaced around the hue circle."""
    colours = []
    for k in range(n):
        r, g, b = colorsys.hsv_to_rgb(k / n, 0.8, 0.9)
        colours.append((int(r * 255), int(g * 255), int(b * 255)))
    return colours


def line_chart(colours, height: int = 600, width: int = 800, line_px: float = 2.5) -> np.ndarray:
    """One thin anti-aliased polyline per colour on white, with black axes.

    Ground truth: len(colours) categories. Each line covers well under 0.5 % of the
    image, like the lines of a real matplotlib chart: this is the case a share threshold
    on the whole image rejects once JPEG compression has blurred the lines.
    Drawn at 4x and shrunk, which gives the soft edges of real anti-aliased plots.
    """
    k = 4
    image = Image.fromarray(blank(height * k, width * k))
    draw = ImageDraw.Draw(image)
    left, base = int(0.12 * width) * k, int(0.9 * height) * k
    for i, colour in enumerate(colours):
        xs = np.linspace(left + 10 * k, (width - 20) * k, 12)
        ys = base - (40 + i * 30) * k - 60 * k * np.abs(np.sin(xs / (90.0 * k) + i))
        draw.line(list(zip(xs.tolist(), ys.tolist())), fill=tuple(colour), width=round(line_px * k))
    draw.line([(left, int(0.08 * height) * k), (left, base), ((width - 15) * k, base)],
              fill=(0, 0, 0), width=2 * k)
    small = image.resize((width, height), Image.Resampling.LANCZOS)
    return np.asarray(small, dtype=np.uint8)


def jpeg_roundtrip(rgb: np.ndarray, quality: int = 50) -> np.ndarray:
    """Compress and decompress as JPEG (blurs thin lines, adds ringing noise)."""
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return np.asarray(Image.open(buffer).convert("RGB"), dtype=np.uint8)
