"""Tests for the PNG/JPEG validation (cvdcheck.gate.validation)."""

import io

import numpy as np
import pytest
from PIL import Image

from cvdcheck.gate.config import ImageLimits
from cvdcheck.gate.validation import InvalidImageError, load_image
from synthetic import bar_chart


def _save_array(tmp_path, array, name, fmt):
    path = tmp_path / name
    Image.fromarray(array).save(path, format=fmt)
    return path


def test_accepts_png(tmp_path):
    path = _save_array(tmp_path, bar_chart([(230, 159, 0)]), "ok.png", "PNG")
    image = load_image(path)
    assert image.source_format == "PNG" and image.rgb.shape == (400, 400, 3)


def test_accepts_jpeg(tmp_path):
    path = _save_array(tmp_path, bar_chart([(0, 158, 115)]), "ok.jpg", "JPEG")
    assert load_image(path).source_format == "JPEG"


def test_missing_file(tmp_path):
    with pytest.raises(InvalidImageError) as error:
        load_image(tmp_path / "absent.png")
    assert error.value.code == "FILE_NOT_FOUND"


def test_renamed_gif_rejected_by_content(tmp_path):
    buffer = io.BytesIO()
    Image.new("RGB", (100, 100), (1, 2, 3)).save(buffer, format="GIF")
    path = tmp_path / "chart.png"
    path.write_bytes(buffer.getvalue())
    with pytest.raises(InvalidImageError) as error:
        load_image(path)
    assert error.value.code == "UNSUPPORTED_FORMAT"


def test_truncated_png_is_corrupt(tmp_path):
    data = _save_array(tmp_path, bar_chart([(230, 159, 0)]), "full.png", "PNG").read_bytes()
    path = tmp_path / "truncated.png"
    path.write_bytes(data[: len(data) // 2])
    with pytest.raises(InvalidImageError) as error:
        load_image(path)
    assert error.value.code == "CORRUPT"


def test_tiny_image_rejected(tmp_path):
    path = _save_array(tmp_path, np.full((10, 10, 3), 200, np.uint8), "tiny.png", "PNG")
    with pytest.raises(InvalidImageError) as error:
        load_image(path)
    assert error.value.code == "TOO_SMALL"


def test_file_size_limit(tmp_path):
    path = _save_array(tmp_path, bar_chart([(230, 159, 0)]), "big.png", "PNG")
    with pytest.raises(InvalidImageError) as error:
        load_image(path, ImageLimits(max_file_bytes=100))
    assert error.value.code == "FILE_SIZE"


def test_transparent_pixels_become_white_not_black(tmp_path):
    rgba = np.zeros((100, 100, 4), dtype=np.uint8)
    rgba[:50] = (200, 30, 30, 255)
    path = tmp_path / "alpha.png"
    Image.fromarray(rgba, "RGBA").save(path)
    rgb = load_image(path).rgb
    assert tuple(rgb[90, 50]) == (255, 255, 255)
    assert tuple(rgb[10, 50]) == (200, 30, 30)