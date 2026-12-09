# Written with help from AI.
# Process: Write code, ask AI (without generating code) what's wrong or could be optimized, rewrite code, repeat.

from dataclasses import dataclass, field, fields
from pathlib import Path

# Find project root
_BASE_DIR = Path(__file__).resolve().parent.parent.parent
_DEFAULT_PLATE_MODEL_PATH = (
    _BASE_DIR / "models" / "plate_detection" / "weights_ncnn_model"
)
_DEFAULT_FOOD_MODEL_PATH = _BASE_DIR / "models" / "food_segmentation" / "best.pt"
_DEFAULT_DB_PATH = _BASE_DIR / "data" / "plates.db"


@dataclass(frozen=True)
class _PathConfigMixin:
    # Turns any Path-annotated string fields to pathlib.Path on init.

    # Called immediately after __init__ finishes assigned attributes
    def __post_init__(self) -> None:
        # Go through each type hint and check if Path, if str, convert to Path
        for f in fields(self):
            field_name = f.name
            field_type = f.type
            if field_type is Path:
                value = getattr(self, field_name)
                if isinstance(value, str):
                    object.__setattr__(self, field_name, Path(value))


# Using dataclasses skips boilerplate
@dataclass(frozen=True)  # Frozen makes sure these values aren't modified at run time
class CameraConfig:
    source: int | str | Path = 0
    resolution: tuple[int, int] = (640, 480)
    fps: int = 30


@dataclass(frozen=True)
class PlateDetectorConfig(_PathConfigMixin):
    model_path: Path = _DEFAULT_PLATE_MODEL_PATH  # Type must be of pathlib.Path
    confidence: float = 0.5
    track_confidence: float = 0.2
    iou: float = 0.45
    image_size: int = 640
    tracker: str = "bytetrack.yaml"


@dataclass(frozen=True)
class PlateRegistryConfig:
    min_hits: int = 30
    max_missed_frames: int = 40
    min_promotion_conf: float = 0.85
    min_crop_size: int = 100


@dataclass(frozen=True)
class FoodSegmenterConfig(_PathConfigMixin):
    model_path: Path = _DEFAULT_FOOD_MODEL_PATH
    confidence: float = 0.5
    image_size: int = 640


@dataclass(frozen=True)
class FoodAnalyzerConfig:
    pass  # TODO: Implement Food analyzer config


@dataclass(frozen=True)
class ImageProcessorConfig:
    max_size: int = 512
    jpeg_quality: int = 85
    low_light: bool = False
    enhance: bool = False


@dataclass(frozen=True)
class BatteryConfig:
    warning_threshold: int = 25
    critical_threshold: int = 10


@dataclass(frozen=True)
class DatabaseConfig(_PathConfigMixin):
    path: Path = _DEFAULT_DB_PATH


@dataclass(frozen=True)
class Config(_PathConfigMixin):
    base_dir: Path = _BASE_DIR
    verbose: bool = False
    camera: CameraConfig = field(default_factory=CameraConfig)
    plate_detector: PlateDetectorConfig = field(default_factory=PlateDetectorConfig)
    plate_registry: PlateRegistryConfig = field(default_factory=PlateRegistryConfig)
    food_segmenter: FoodSegmenterConfig = field(default_factory=FoodSegmenterConfig)
    food_analyzer: FoodAnalyzerConfig = field(default_factory=FoodAnalyzerConfig)
    image_processor: ImageProcessorConfig = field(default_factory=ImageProcessorConfig)
    battery: BatteryConfig = field(default_factory=BatteryConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    # TODO: Add a field for log
