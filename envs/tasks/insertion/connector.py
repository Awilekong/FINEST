"""USB-A and Type-C connector insertion task."""

from __future__ import annotations

from envs import assets as insert_assets

from .base import StandardInsertionEnv


class ConnectorInsertionEnv(StandardInsertionEnv):
    TASK_ID = "connector_insert"
    TASK_VARIANT = "connector_insert_v1"

    def _compute_success_metrics(self) -> bool:
        if not super()._compute_success_metrics():
            return False
        return bool(
            self._max_penetration_between_bodies(
                {int(self._peg_body_id)},
                {int(self._socket_body_id)},
            )
            <= insert_assets.CONNECTOR_STRICT_PENETRATION_TOLERANCE_M
        )


__all__ = ["ConnectorInsertionEnv"]
