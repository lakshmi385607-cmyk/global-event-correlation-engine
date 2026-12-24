import json
import os
from pathlib import Path

from .models import Event

DEFAULT = Path(__file__).resolve().parents[2] / "data" / "sample_events.json"


def load_events(path: str | Path | None = None) -> list[Event]:
    path = Path(path or os.getenv("GECE_EVENTS", DEFAULT))
    return [Event(**row) for row in json.loads(path.read_text())]
