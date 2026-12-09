# Written with help from AI.
# Process: Write code, ask AI (without generating code) what's wrong or could be optimized, rewrite code, repeat.

from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from typing import Any


@dataclass
class Plate:
    # Object must have these values on creation
    plate_id: str
    crop_path: str

    # Values assigned later in pipeline, specify type, but assign them default values
    overlay_path: str | None = None  # Saved visualization with food masks drawn
    food_items: list[dict[str, Any]] = field(
        default_factory=list
    )  # example: [{"label": "rice", "area_ratio": 0.35, "grams": 180}]
    analysis: dict[str, Any] = field(
        default_factory=dict
    )  # example: {"total_calories": 520, "waste_pct": 12.0}
    status: str = "pending"  # "pending" -> "analyzed" -> "failed"
    timestamp: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )  # lambda is like a temp function

    # The reason why we use field() for mutable objects is to prevent that object
    # from being shared across memory. Immutable objects like integers create new objects
    # when operations like addition are done to them. However, for objects that are mutable,
    # meaning objects that can be changed in memory without creating a new object, using field(default_factory=list),
    # we tell python to not share one list, but to build a new list everytime the object is created.

    # Dunder method, changes how Plate is printed when passed to print()
    # Written with help from AI
    def __str__(self) -> str:
        lines = [f"{type(self).__name__}:"]
        for f in fields(self):
            lines.append(f"  {f.name}: {getattr(self, f.name)!r}")
        return "\n".join(lines)
