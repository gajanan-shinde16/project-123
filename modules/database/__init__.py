"""SQLite persistence layer for surveillance detections, incidents, summaries, and metrics."""

from modules.database.db import SurveillanceDB
from modules.database.models import SCHEMA_SQL

__all__ = [
    "SCHEMA_SQL",
    "SurveillanceDB",
]
