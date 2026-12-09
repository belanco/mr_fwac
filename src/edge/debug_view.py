# AI GENERATED (TEMPORARY, FOR DEBUGGING)
import cv2
import numpy as np

from edge.plate_detector import PlateDetection
from edge.plate_registry import PlateRegistry


def render_debug_window(
        frame: np.ndarray,
        detections: list[PlateDetection],
        registry: PlateRegistry,
        window_name: str = "MR. FWAC Debug",
) -> bool:
    """Draw detections and track promotion status. Returns False if user pressed 'q'."""
    annotated = frame.copy()

    for det in detections:
        x1, y1, x2, y2 = det.bbox
        track = (
            registry._active_tracks.get(det.track_id)
            if det.track_id is not None
            else None
        )
        is_promoted = track.promoted if track is not None else False
        hits = track.hits if track is not None else 0

        # Green once promoted, yellow while still stabilizing
        color = (0, 255, 0) if is_promoted else (0, 215, 255)
        status = "PROMOTED" if is_promoted else "tracking"
        label = f"id:{det.track_id} {det.confidence:.2f} hits:{hits} [{status}]"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            annotated,
            label,
            (x1, max(y1 - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )

    cv2.imshow(window_name, annotated)
    return (cv2.waitKey(1) & 0xFF) != ord("q")
