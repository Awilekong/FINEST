from __future__ import annotations

from types import MethodType
from typing import Any, Optional, Sequence

import mujoco
import numpy as np
from gymnasium.envs.mujoco.mujoco_rendering import (
    MujocoRenderer as GymnasiumMujocoRenderer,
)


def _add_marker_to_scene(viewer, marker: dict[str, Any]) -> None:
    if viewer.scn.ngeom >= viewer.scn.maxgeom:
        raise RuntimeError(f"Ran out of geoms. maxgeom: {viewer.scn.maxgeom}")

    geom = viewer.scn.geoms[viewer.scn.ngeom]
    mujoco.mjv_initGeom(
        geom,
        marker.get("type", mujoco.mjtGeom.mjGEOM_BOX),
        np.asarray(marker.get("size", [0.1, 0.1, 0.1]), dtype=np.float64),
        np.asarray(marker.get("pos", [0.0, 0.0, 0.0]), dtype=np.float64),
        np.asarray(marker.get("mat", np.eye(3)), dtype=np.float64).reshape(9),
        np.asarray(marker.get("rgba", [1.0, 1.0, 1.0, 1.0]), dtype=np.float32),
    )
    for key, value in marker.items():
        if key in {"type", "size", "pos", "mat", "rgba"}:
            continue
        if not hasattr(geom, key):
            raise ValueError(f"MjvGeom doesn't have field {key}")
        if isinstance(value, str):
            if key != "label":
                raise ValueError("Only label can be a string in MjvGeom")
            geom.label = value
        elif np.isscalar(value):
            setattr(geom, key, value)
        else:
            attribute = getattr(geom, key)
            attribute[:] = np.asarray(value).reshape(attribute.shape)
    viewer.scn.ngeom += 1


class MujocoRenderer(GymnasiumMujocoRenderer):
    """Compatibility wrapper for Gymnasium 0.29 and 1.x MuJoCo renderers."""

    def __init__(self, model, data, *args, width=None, height=None, **kwargs):
        if width is None:
            width = int(model.vis.global_.offwidth)
        if height is None:
            height = int(model.vis.global_.offheight)
        super().__init__(model, data, *args, width=width, height=height, **kwargs)

    def render(
        self,
        render_mode: Optional[str],
        camera_id: Optional[int] = None,
        camera_name: Optional[str] = None,
        markers: Sequence[dict[str, Any]] | None = None,
    ):
        if markers and render_mode == "rgb_array":
            viewer = self._get_viewer(render_mode)
            viewer._add_marker_to_scene = MethodType(_add_marker_to_scene, viewer)
            marker_count = len(viewer._markers)
            for marker in markers:
                viewer.add_marker(**marker)
        else:
            viewer = None
            marker_count = 0
        try:
            try:
                return super().render(
                    render_mode=render_mode,
                    camera_id=camera_id,
                    camera_name=camera_name,
                )
            except TypeError as exc:
                if "unexpected keyword argument" not in str(exc):
                    raise

            if camera_id is not None and camera_name is not None:
                raise ValueError("camera_id and camera_name cannot both be specified.")

            if camera_name is not None:
                camera_id = mujoco.mj_name2id(
                    self.model,
                    mujoco.mjtObj.mjOBJ_CAMERA,
                    camera_name,
                )

            if camera_id is not None:
                self.camera_id = camera_id

            return super().render(render_mode=render_mode)
        finally:
            if viewer is not None:
                del viewer._markers[marker_count:]
