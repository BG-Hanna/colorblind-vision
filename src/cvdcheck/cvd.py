"""cvd.py - colour-blindness simulation and colour differences.   Owner: Fairouz

    as_rgb(palette)             colours or "#RRGGBB" strings -> Kx3 uint8 array
    simulate(palette, cvd)      colours as seen with "protan" | "deutan" | "tritan"
    rgb_to_lab(rgb)             sRGB -> Lab (distance in Lab matches what the eye sees)
    ciede2000(lab1, lab2)       difference between Lab colours
    pairwise_de(palette, cvd)   KxK table of differences (cvd optional)

Simulation: Machado et al. (2009), severity 1.0. http://www.inf.ufrgs.br/~oliveira/pubs_files/CVD_Simulation/CVD_Simulation.html
Colour difference: Sharma et al. (2005). 
                   CIEDE2000 scale: about 2 is barely visible, 15 or more is clearly different.
"""
import numpy as np

CVD_TYPES = ("protan", "deutan", "tritan")

# Machado et al. matrices
MATRICES = {
    "protan": np.array([[0.152286, 1.052583, -0.204868],
                        [0.114503, 0.786281, 0.099216],
                        [-0.003882, -0.048116, 1.051998]]),
    "deutan": np.array([[0.367322, 0.860646, -0.227968],
                        [0.280085, 0.672501, 0.047413],
                        [-0.011820, 0.042940, 0.968881]]),
    "tritan": np.array([[1.255528, -0.076749, -0.178779],
                        [-0.078411, 0.930809, 0.147602],
                        [0.004733, 0.691367, 0.303900]]),
}

# helpers
def as_rgb(palette):
    """Kx3 uint8 array from an array-like of colours or a list of '#RRGGBB' strings."""
    if isinstance(palette, str):
        palette = [palette]
    if len(palette) and isinstance(palette[0], str):
        palette = [[int(h.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)] for h in palette]
    arr = np.asarray(palette)
    if arr.size == 0 or arr.shape[-1] != 3:
        raise ValueError(f"expected colours with 3 channels, got shape {arr.shape}")
    return np.clip(np.rint(arr), 0, 255).astype(np.uint8).reshape(-1, 3)

def _to_linear(srgb):
    """Screen values in [0, 1] -> real light intensity (undo the gamma curve)."""
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)

def _to_srgb(linear):
    """Real light intensity in [0, 1] -> screen values (put the gamma curve back)."""
    return np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)

###################################################################

# simulation
def simulate(palette, cvd):
    """Colours (any shape ending in 3, uint8) as seen with `cvd`; same shape back."""
    if cvd not in MATRICES:
        raise ValueError(f"Unknown CVD type {cvd!r}. Choose from {CVD_TYPES}.")
    rgb = np.asarray(palette)
    linear = _to_linear(rgb.reshape(-1, 3) / 255)
    seen = np.clip(linear @ MATRICES[cvd].T, 0.0, 1.0)
    return np.rint(_to_srgb(seen) * 255).astype(np.uint8).reshape(rgb.shape)

###################################################################

# linear RGB -> XYZ and the white point, used to reach Lab
_RGB_TO_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                        [0.2126729, 0.7151522, 0.0721750],
                        [0.0193339, 0.1191920, 0.9503041]])
_WHITE_D65 = np.array([0.95047, 1.0, 1.08883])

# colour difference
def rgb_to_lab(rgb):
    """sRGB uint8 (..., 3) -> CIE L*a*b* (..., 3), where distance matches what the eye sees."""
    xyz = _to_linear(np.asarray(rgb, dtype=np.float64) / 255) @ _RGB_TO_XYZ.T / _WHITE_D65
    d = 6 / 29
    f = np.where(xyz > d ** 3, np.cbrt(xyz), xyz / (3 * d * d) + 4 / 29)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)

def ciede2000(lab1, lab2):
    """Colour difference between two Lab arrays (..., 3); broadcasts like numpy."""
    L1, a1, b1 = np.moveaxis(np.asarray(lab1, dtype=np.float64), -1, 0)
    L2, a2, b2 = np.moveaxis(np.asarray(lab2, dtype=np.float64), -1, 0)
    # chroma, with the correction for near-grey colours
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    C_avg7 = ((C1 + C2) / 2) ** 7
    G = 0.5 * (1 - np.sqrt(C_avg7 / (C_avg7 + 25.0 ** 7)))
    a1, a2 = (1 + G) * a1, (1 + G) * a2
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    h1 = np.degrees(np.arctan2(b1, a1)) % 360
    h2 = np.degrees(np.arctan2(b2, a2)) % 360
    # differences in lightness, chroma and hue
    both_coloured = C1 * C2 != 0
    dh = h2 - h1
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    dh = np.where(both_coloured, dh, 0.0)
    dL, dC = L2 - L1, C2 - C1
    dH = 2 * np.sqrt(C1 * C2) * np.sin(np.radians(dh / 2))
    # averages
    L_avg, C_avg = (L1 + L2) / 2, (C1 + C2) / 2
    h_sum = h1 + h2
    h_avg = np.where(~both_coloured, h_sum,
                     np.where(np.abs(h1 - h2) <= 180, h_sum / 2,
                              np.where(h_sum < 360, (h_sum + 360) / 2, (h_sum - 360) / 2)))
    # weights that adapt to lightness, chroma and hue
    h = np.radians(h_avg)
    T_hue = (1 - 0.17 * np.cos(h - np.radians(30)) + 0.24 * np.cos(2 * h)
         + 0.32 * np.cos(3 * h + np.radians(6)) - 0.20 * np.cos(4 * h - np.radians(63)))
    S_L = 1 + 0.015 * (L_avg - 50) ** 2 / np.sqrt(20 + (L_avg - 50) ** 2)
    S_C = 1 + 0.045 * C_avg
    S_H = 1 + 0.015 * C_avg * T_hue
    # blue-region rotation term
    R_C = 2 * np.sqrt(C_avg ** 7 / (C_avg ** 7 + 25.0 ** 7))
    R_T = -np.sin(np.radians(60 * np.exp(-(((h_avg - 275) / 25) ** 2)))) * R_C
    
    tl, tc, th = dL / S_L, dC / S_C, dH / S_H
    return np.sqrt(np.maximum(tl ** 2 + tc ** 2 + th ** 2 + R_T * tc * th, 0.0))

def pairwise_de(palette, cvd=None):
    """KxK symmetric table of differences between the colours of `palette`.
    With `cvd`, the colours are simulated for that type first."""
    rgb = as_rgb(palette)
    if cvd is not None:
        rgb = simulate(rgb, cvd)
    lab = rgb_to_lab(rgb)
    return ciede2000(lab[:, None, :], lab[None, :, :])