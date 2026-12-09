# Written with help from AI.
# Process: Write code, ask AI (without generating code) what's wrong or could be optimized, rewrite code, repeat.

from dataclasses import dataclass, field
from typing import Any

import cv2

from shared.config import CameraConfig

# Picamera is not strictly necessary, only if running on raspberrypi
try:
    from picamera2 import Picamera2
except ImportError:
    Picamera2 = None


@dataclass
class Camera:
    config: CameraConfig
    _cap: Any = field(default=None, init=False)
    _use_picam: bool = field(default=False, init=False, repr=False)

    def start(self) -> None:
        # Check if camera already started
        if self._cap is not None:
            raise RuntimeError("Camera is already initialized")

        source = self.config.source
        width, height = self.config.resolution
        fps = self.config.fps

        # Init Picamera2 on Raspberry Pi
        if (
            isinstance(source, int) and Picamera2 is not None
        ):  # isinstance() is prefered over type() b/c respects inheritance
            self._use_picam = True
            self._cap = Picamera2(camera_num=source)

            cam_config = self._cap.create_preview_configuration(
                main={"format": "RGB888", "size": (width, height)},
                controls={"FrameRate": fps},
            )

            self._cap.configure(cam_config)
            self._cap.start()
            return

        # Otherwise, use OpenCV
        else:
            self._use_picam = False
            self._cap = cv2.VideoCapture(source)

            if not self._cap.isOpened():
                self._cap.release()
                self._cap = None
                raise RuntimeError(f"Failed to open video source: {source}")

            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self._cap.set(cv2.CAP_PROP_FPS, fps)

    def capture(self):
        if not self.is_running():
            raise RuntimeError("Camera is not running")

        if self._use_picam:
            return self._cap.capture_array()

        ret, frame = self._cap.read()
        return frame if ret else None

    def is_running(self) -> bool:
        if self._cap is None:
            return False

        if self._use_picam:
            return self._cap.started

        return self._cap.isOpened()

    def stop(self) -> None:
        if self._cap is None:
            return

        if self._use_picam:
            self._cap.stop()
            self._cap.close()
        else:
            self._cap.release()

        self._cap = None
