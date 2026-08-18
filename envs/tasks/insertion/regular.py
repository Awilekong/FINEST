"""Regular-shape insertion task."""

from __future__ import annotations

from .base import StandardInsertionEnv


class RegularInsertionEnv(StandardInsertionEnv):
    TASK_ID = "regular_insert"
    TASK_VARIANT = "regular_insert_v1"


__all__ = ["RegularInsertionEnv"]
