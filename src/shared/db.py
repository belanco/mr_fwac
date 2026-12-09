# Written with help from AI, don't fully understand yet
import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime

from shared.config import DatabaseConfig
from shared.plate import Plate


@dataclass(repr=False)
class Database:
    config: DatabaseConfig
    _conn: sqlite3.Connection = field(init=False, repr=False)

    def __post_init__(self) -> None:
        # Create the data/ folder if it doesn't exit already
        self.config.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.config.path, timeout=10.0)
        # Configure query results to behave like dicts instead of tuples
        self._conn.row_factory = sqlite3.Row
        self._configure()
        self._create_tables()

    def _configure(self) -> None:
        # Enable Write-Ahead logging so worker can read "pending" plates while edge_main.py writes new plates.
        self._conn.execute("PRAGMA journal_mode=WAL;")
        # Reduce SD card fsync writes
        self._conn.execute("PRAGMA synchronous=NORMAL;")

    def _create_tables(self) -> None:
        self._conn.execute(
            # TODO: Load table dynamically instead of hard-coded
            """
            CREATE TABLE IF NOT EXISTS plates
            (
                plate_id
                TEXT
                PRIMARY
                KEY,
                crop_path
                TEXT
                NOT
                NULL,
                overlay_path
                TEXT,
                food_items
                TEXT
                NOT
                NULL
                DEFAULT
                '[]',
                analysis
                TEXT
                NOT
                NULL
                DEFAULT
                '{}',
                status
                TEXT
                NOT
                NULL
                DEFAULT
                'pending',
                timestamp
                TEXT
                NOT
                NULL
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_plates_status ON plates (status);"
        )
        self._conn.commit()

    def save_plate(self, plate: Plate) -> None:
        with self._conn:
            # Insert to row, if exists, update instead
            self._conn.execute(
                """
                INSERT INTO plates (plate_id, crop_path, overlay_path,
                                    food_items, analysis, status, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(plate_id) DO
                UPDATE SET
                    crop_path = excluded.crop_path,
                    overlay_path = excluded.overlay_path,
                    food_items = excluded.food_items,
                    analysis = excluded.analysis,
                    status = excluded.status,
                    timestamp = excluded.timestamp
                """,
                (
                    plate.plate_id,
                    plate.crop_path,
                    plate.overlay_path,
                    json.dumps(plate.food_items),
                    json.dumps(plate.analysis),
                    plate.status,
                    plate.timestamp.isoformat(),
                ),
            )

    def get_by_status(self, status: str = "pending", limit: int = 10) -> list[Plate]:
        rows = self._conn.execute(
            """
            SELECT *
            FROM plates
            WHERE status = ?
            ORDER BY timestamp ASC
                LIMIT ?
            """,
            (status, limit),
        ).fetchall()
        return [self._row_to_plate(row) for row in rows]

    def update_status(self, plate_id: str, status: str) -> None:
        with self._conn:
            self._conn.execute(
                "UPDATE plates SET status = ? WHERE plate_id = ?",
                (status, plate_id),
            )

    @staticmethod
    def _row_to_plate(row: sqlite3.Row) -> Plate:
        return Plate(
            plate_id=row["plate_id"],
            crop_path=row["crop_path"],
            overlay_path=row["overlay_path"],
            food_items=json.loads(row["food_items"]),
            analysis=json.loads(row["analysis"]),
            status=row["status"],
            timestamp=datetime.fromisoformat(row["timestamp"]),
        )

    def close(self) -> None:
        self._conn.close()
