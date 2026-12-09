# Written with help from AI.
# Process: Write code, ask AI (without generating code) what's wrong or could be optimized, rewrite code, repeat.

from pathlib import Path

import cv2
import numpy as np

from edge.plate_registry import TrackedPlate
from shared.config import ImageProcessorConfig

# CLAHE enhances details in low light. Recommendation from AI.
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


# Values in this function chosen from recommendation from AI.
def _process_crop(
    crop_bgr: np.ndarray,
    max_size: int = 512,
    low_light: bool = False,
    enhance: bool = True,
) -> np.ndarray:
    image = crop_bgr

    # Reduce resolution proportionally if larger than max_size
    scale = min(1.0, max_size / max(image.shape[:2]))
    if scale < 1.0:
        image = cv2.resize(
            image, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )

    # Edge-preserving denoise
    if low_light:
        image = cv2.bilateralFilter(image, d=5, sigmaColor=35, sigmaSpace=35)

    # Local luminance contrast + mild sharpening
    if enhance:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        l_chan = _CLAHE.apply(l_chan)
        contrasted = cv2.cvtColor(
            cv2.merge([l_chan, a_chan, b_chan]), cv2.COLOR_LAB2BGR
        )

        blurred = cv2.GaussianBlur(contrasted, (3, 3), sigmaX=1.0)
        image = cv2.addWeighted(contrasted, 1.3, blurred, -0.3, 0)

    return image


def save_plate_crop(
    tracked: TrackedPlate,
    output_dir: Path,
    config: ImageProcessorConfig,
) -> Path:
    if tracked.best_crop is None:
        raise ValueError(f"TrackedPlate {tracked.plate_id} has no crop to save")

    processed = _process_crop(
        tracked.best_crop,
        max_size=config.max_size,
        low_light=config.low_light,
        enhance=config.enhance,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    crop_path = output_dir / f"{tracked.plate_id}.jpg"
    ok = cv2.imwrite(
        str(crop_path),
        processed,
        [cv2.IMWRITE_JPEG_QUALITY, config.jpeg_quality],
    )
    if not ok:
        raise OSError(f"Failed to write plate crop to {crop_path}")

    return crop_path
