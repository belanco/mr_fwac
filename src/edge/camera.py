from dataclasses import dataclass, field
from typing import Any

import cv2

from shared.config import CameraConfig

try:
    from picamera2 import Picamera2
except ImportError:
    Picamera2 = None


@dataclass
class Camera:
    config: CameraConfig
    cap: Any = field(default=None, init=False)
    _use_picam: bool = field(default=False, init=False)

    def start(self) -> None:
        width, height = self.config.resolution
        fps = self.config.fps

        # Use Picamera2 on Raspberry Pi when source is an integer index (e.g., 0)
        if isinstance(self.config.source, int) and Picamera2 is not None:
            self._use_picam = True
            self.cap = Picamera2(camera_num=self.config.source)
            cam_config = self.cap.create_preview_configuration(
                main={"format": "RGB888", "size": (width, height)},
                controls={"FrameRate": fps},
            )
            self.cap.configure(cam_config)
            self.cap.start()
            return

        # Fallback to OpenCV for laptop webcams or video files
        self._use_picam = False
        self.cap = cv2.VideoCapture(self.config.source)
        if not self.cap.isOpened():
            self.cap.release()
            self.cap = None
            raise RuntimeError(
                f"Failed to open video source: {self.config.source}"
            )

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, self.config.fps)

    def capture(self):
        if not self.is_running():
            raise RuntimeError("Camera is not running")

        if self._use_picam:
            return self.cap.capture_array()

        ret, frame = self.cap.read()
        return frame if ret else None

    def is_running(self) -> bool:
        if self.cap is None:
            return False
        if self._use_picam:
            return self.cap.started
        return self.cap.isOpened()

    def stop(self) -> None:
        if self.cap is not None:
            if self._use_picam:
                self.cap.stop()
                self.cap.close()
            else:
                self.cap.release()
            self.cap = None
