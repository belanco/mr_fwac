# Written with help from AI.
# Process: Write code, ask AI (without generating code) what's wrong or could be optimized, rewrite code, repeat.

from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO
from ultralytics.engine.results import Results

from shared.config import PlateDetectorConfig


@dataclass(
    frozen=True
)  # Frozen because values aren't updated past when the object is created
class PlateDetection:
    bbox: tuple[int, int, int, int]
    confidence: float
    track_id: int | None = (
        None  # Default to none because detection can exist before a tracking_id is assigned
    )


# Load detection model
def load_model(config: PlateDetectorConfig, verbose: bool = False) -> YOLO:
    return YOLO(model=config.model_path, task="detect", verbose=verbose)


# detect_plates should not be determining what is and isn't a plate, just a detection picked up by the model.
# Promotion from a detection to a plate should be handled by plate_registry.py
def detect_plates(
    model: YOLO,
    frame: np.ndarray,
    config: PlateDetectorConfig,
    verbose: bool = False,
) -> list[PlateDetection]:
    # Run detection model
    results = model.track(
        source=frame,
        imgsz=config.image_size,
        conf=config.confidence,
        persist=True,
        tracker=config.tracker,
        verbose=verbose,
    )

    return _parse_results(results[0], require_id=False)


# Functions beginning with an underscore are internal. Should not be called outside of plate_detector.py
# Built with help from AI
def _parse_results(result: Results) -> list[PlateDetection]:
    # If no boxes are detected, return an empty list. Prevents crashes on .xyxy
    if result.boxes is None:
        return []
    # YOLO can detect a box before ByteTrack has assigned an ID. Both must be present.
    if result.boxes.id is None:
        return []

    # Extract data and convert to standard NumPy arrays. Moves the data off the GPU into system RAM
    boxes = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()

    # Convert tracking ID's
    ids = (
        # ID's stored as float tensors, converts to clean python list of integers
        result.boxes.id.int().cpu().tolist()
        # Create placeholder list of None's if no ID's detected. Ensures zip() has equal length lists.
        if result.boxes.id is not None
        else [None] * len(boxes)
    )

    # Initialize list of detections
    detections: list[PlateDetection] = []

    # Get height and width for clamping bbox values to makes sure they don't go over the frame.
    height, width = result.orig_shape

    # Unpack variables, assign them to the PlateDetection object, and append that object to a list
    for box, conf, track_id in zip(boxes, confs, ids):
        x1, y1, x2, y2 = map(int, box)

        # Clamp coordinates to frame boundaries
        x1 = max(0, min(x1, width))
        y1 = max(0, min(y1, height))
        x2 = max(0, min(x2, width))
        y2 = max(0, min(y2, height))

        # Skip boxes that collapse to zero width or height
        if x2 <= x1 or y2 <= y1:
            continue

        detections.append(
            PlateDetection(
                bbox=(x1, y1, x2, y2),
                confidence=float(conf),
                track_id=track_id,
            )
        )

    return detections
