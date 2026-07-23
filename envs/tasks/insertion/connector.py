"""USB-A and Type-C connector insertion task."""

from __future__ import annotations

from .base import StandardInsertionEnv


class ConnectorInsertionEnv(StandardInsertionEnv):
    TASK_ID = "connector_insert"
    TASK_VARIANT = "connector_insert_v1"


__all__ = ["ConnectorInsertionEnv"]
