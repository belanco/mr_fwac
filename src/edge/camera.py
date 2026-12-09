from dataclasses import dataclass, field

import cv2

from shared.config import CameraConfig


@dataclass
class Camera:
    config: CameraConfig
    cap: cv2.VideoCapture | None = field(default=None, init=False)

    def start(self) -> None:
        self.cap = cv2.VideoCapture(self.config.source)

        if not self.cap.isOpened():
            self.cap.release()
            self.cap = None
            raise RuntimeError(
                f"Failed to open video source: {self.config.source}"
            )

        width, height = self.config.resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, self.config.fps)

    def capture(self):
        if not self.is_running():
            raise RuntimeError("Camera is not running")

        ret, frame = self.cap.read()
        return frame if ret else None

    def is_running(self) -> bool:
        return self.cap is not None and self.cap.isOpened()

    def stop(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
