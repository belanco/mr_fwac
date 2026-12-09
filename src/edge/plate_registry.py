# Written with help from AI.
# Process: Write code, ask AI (without generating code) what's wrong or could be optimized, rewrite code, repeat.

import uuid
from dataclasses import dataclass, field

import numpy as np

from edge.plate_detector import PlateDetection
from shared.config import PlateRegistryConfig


@dataclass
class TrackedPlate:
    track_id: int
    # Using field() for plate_id because uuid4() needs to be called when new instances are created instead of once
    # at class definition time.
    plate_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    best_conf: float = 0.0
    # Allowing best_crop to start as None lets us ignore unwanted frames and only
    # populate when the whole plate is in frame.
    best_crop: np.ndarray | None = field(
        default=None, repr=False
    )  # repr=False prevents user from printing the raw numpy pixel values.
    hits: int = 0
    last_seen_frame: int = 0
    promoted: bool = False


# TODO: Split up into seperate functions
@dataclass
class PlateRegistry:
    config: PlateRegistryConfig = field(default_factory=PlateRegistryConfig)
    _active_tracks: dict[int, TrackedPlate] = field(
        default_factory=dict, init=False
    )  # init=False creates the dictionary cleanly without having to pass starting values.
    _frame_count: int = field(default=0, init=False)

    def update(
        self, detections: list[PlateDetection], frame: np.ndarray
    ) -> list[TrackedPlate]:
        # Keep track of internal frame count
        self._frame_count += 1

        # Process detections
        for detection in detections:
            # Skip detections without a track_id
            if detection.track_id is None:
                continue

            # Check if detection is in _active_tracks
            if detection.track_id not in self._active_tracks:
                self._active_tracks[detection.track_id] = TrackedPlate(
                    track_id=detection.track_id
                )

            # Grab reference to TrackedPlate Object
            track = self._active_tracks[detection.track_id]
            # Update hits and last_seen_frame
            track.hits += 1
            track.last_seen_frame = self._frame_count

            # Update confidence if a higher confidence appears
            if not track.promoted and detection.confidence > track.best_conf:
                track.best_conf = detection.confidence

                # Slice best crop TODO: Add padding to coordinates, give coordinates back to Plate object,
                x1, y1, x2, y2 = detection.bbox  # Unpack coordinates
                track.best_crop = (
                    frame[y1:y2, x1:x2].copy()
                )  # Copy to avoid storing entire frame in memory (thank you, Gemini)

        # Promote stabilized tracks
        newly_promoted: list[TrackedPlate] = []
        for track in self._active_tracks.values():
            if (
                not track.promoted
                and track.hits >= self.config.min_hits  # Check if enough detections
                and track.best_conf
                >= self.config.min_promotion_conf  # Check if confidence is high enough
                and track.best_crop is not None  # Check if valid image slice exists
                and min(track.best_crop.shape[:2]) >= self.config.min_crop_size
            ):
                track.promoted = True
                newly_promoted.append(track)

        # Clean up. Expire tracks that have left the camera view
        expired_ids: list[int] = []
        for track_id, track in self._active_tracks.items():
            if (
                self._frame_count - track.last_seen_frame
                > self.config.max_missed_frames
            ):
                expired_ids.append(track_id)

        for track_id in expired_ids:
            del self._active_tracks[track_id]

        return newly_promoted
