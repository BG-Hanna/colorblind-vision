"""Accept only well-formed PNG or JPEG files and decode them to RGB.

Checks, in order, each failure with a stable error code:
  1. file exists and size is sensible          FILE_NOT_FOUND / FILE_SIZE
  2. magic bytes say PNG or JPEG               UNSUPPORTED_FORMAT
  3. file decodes (CRC, truncation)            CORRUPT
  4. dimensions within limits                  TOO_SMALL / TOO_LARGE
  5. decoded format matches the magic bytes    CORRUPT

Magic bytes are read before Pillow: a GIF renamed "chart.png" is rejected by content.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .config import ImageLimits

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"


class InvalidImageError(Exception):
    """An input was rejected. `code` is stable and safe to log or to test against."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class DecodedImage:
    rgb: np.ndarray  # (H, W, 3) uint8, transparency composited on white
    source_format: str  # "PNG" or "JPEG"


def load_image(path, limits: ImageLimits = ImageLimits()) -> DecodedImage:
    """Validate a PNG/JPEG file on disk and return it as RGB uint8."""
    path = Path(path)
    if not path.is_file():
        raise InvalidImageError("FILE_NOT_FOUND", f"No file at {path}.")

    size_bytes = path.stat().st_size
    if size_bytes == 0 or size_bytes > limits.max_file_bytes:
        raise InvalidImageError(
            "FILE_SIZE",
            f"File size {size_bytes} bytes is outside 1 to {limits.max_file_bytes}.",
        )

    expected_format = _format_from_magic(path)
    _verify_structure(path)

    try:
        with Image.open(path) as img:
            width, height = img.size
            _check_dimensions(width, height, limits)
            img.load()
            decoded_format = img.format
            img = ImageOps.exif_transpose(img)  # honour phone-camera rotation
            rgb = _to_rgb_on_background(img, limits.transparent_background)
    except InvalidImageError:
        raise
    except Image.DecompressionBombError as exc:
        raise InvalidImageError("TOO_LARGE", "Image is too large to process.") from exc
    except (OSError, SyntaxError, ValueError) as exc:
        raise InvalidImageError("CORRUPT", "The file could not be decoded.") from exc

    if decoded_format != expected_format:
        raise InvalidImageError(
            "CORRUPT",
            f"Header says {expected_format} but the decoder reads {decoded_format}.",
        )
    return DecodedImage(rgb=rgb, source_format=expected_format)


def _format_from_magic(path: Path) -> str:
    with path.open("rb") as handle:
        header = handle.read(8)
    if header.startswith(PNG_MAGIC):
        return "PNG"
    if header.startswith(JPEG_MAGIC):
        return "JPEG"
    raise InvalidImageError("UNSUPPORTED_FORMAT", "Only PNG and JPEG files are accepted.")


def _verify_structure(path: Path) -> None:
    """Check the file structure (PNG chunk CRCs, JPEG markers) without decoding pixels."""
    try:
        with Image.open(path) as probe:
            probe.verify()
    except Image.DecompressionBombError as exc:
        raise InvalidImageError("TOO_LARGE", "Image is too large to process.") from exc
    except (OSError, SyntaxError, ValueError) as exc:
        raise InvalidImageError("CORRUPT", "The file is damaged or truncated.") from exc


def _check_dimensions(width: int, height: int, limits: ImageLimits) -> None:
    if width * height > limits.max_pixels:
        raise InvalidImageError(
            "TOO_LARGE", f"{width}x{height} pixels exceeds the limit of {limits.max_pixels}."
        )
    if min(width, height) < limits.min_side_px:
        raise InvalidImageError(
            "TOO_SMALL", f"{width}x{height} is smaller than {limits.min_side_px} px on one side."
        )


def _to_rgb_on_background(img: Image.Image, background: tuple) -> np.ndarray:
    """RGB uint8 array. Transparent pixels take the background colour.

    Without this, a transparent PNG (black RGB under alpha 0) would read as black ink.
    """
    has_alpha = img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info)
    if has_alpha:
        rgba = img.convert("RGBA")
        base = Image.new("RGBA", rgba.size, tuple(background) + (255,))
        return np.asarray(Image.alpha_composite(base, rgba).convert("RGB"), dtype=np.uint8)
    return np.asarray(img.convert("RGB"), dtype=np.uint8)