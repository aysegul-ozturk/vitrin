"""Event payload accepted by POST /events. Storage lives in pipeline/store.py."""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from pipeline.store import EventStore  # noqa: F401  (re-exported for the API and tests)


class Event(BaseModel):
    event_id: str = Field(min_length=1, max_length=128)
    user_id: str = Field(min_length=1, max_length=128)
    parent_asin: str = Field(min_length=1, max_length=32)
    event_type: Literal["purchase", "review"] = "purchase"
    occurred_at: datetime
