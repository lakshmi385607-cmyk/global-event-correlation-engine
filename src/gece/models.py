from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class Category(str, Enum):
    FINANCIAL = "financial"
    GEOPOLITICAL = "geopolitical"
    ECONOMIC = "economic"
    OTHER = "other"


class Event(BaseModel):
    id: str
    timestamp: datetime
    title: str
    body: str = ""
    entities: list[str] = Field(default_factory=list)
    severity: float = Field(0.5, ge=0, le=1)
    category: Category | None = None

    @property
    def text(self) -> str:
        return f"{self.title}. {self.body}".strip()


class Link(BaseModel):
    """A directed, time-ordered association. It is evidence of relatedness, not causation."""

    source: str
    target: str
    score: float
    similarity: float
    entity_overlap: float
    lag_hours: float


class Assessment(BaseModel):
    query: str
    risk: float
    level: str
    summary: str
    citations: list[str]
    groundedness: float
