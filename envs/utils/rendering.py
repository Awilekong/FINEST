from __future__ import annotations

from types import MethodType
from typing import Any, Optional, Sequence

import mujoco
import numpy as np
from gymnasium.envs.mujoco.mujoco_rendering import (
    MujocoRenderer as GymnasiumMujocoRenderer,
)


def _add_marker_to_scene_without_texture_fields(viewer, marker: dict[str, Any]) -> None:
    if viewer.scn.ngeom >= viewer.scn.maxgeom:
        raise RuntimeError(f"Ran out of geoms. maxgeom: {viewer.scn.maxgeom}")

    geom = viewer.scn.geoms[viewer.scn.ngeom]
    geom_type = marker.get("type", mujoco.mjtGeom.mjGEOM_BOX)
    size = np.asarray(marker.get("size", [0.1, 0.1, 0.1]), dtype=np.float64)
    pos = np.asarray(marker.get("pos", [0.0, 0.0, 0.0]), dtype=np.float64)
    mat = np.asarray(marker.get("mat", np.eye(3)), dtype=np.float64).reshape(9)
    rgba = np.asarray(marker.get("rgba", [1.0, 1.0, 1.0, 1.0]), dtype=np.float32)
    mujoco.mjv_initGeom(geom, geom_type, size, pos, mat, rgba)
    geom.objtype = mujoco.mjtObj.mjOBJ_UNKNOWN
    geom.objid = -1
    geom.category = mujoco.mjtCatBit.mjCAT_DECOR
    if "label" in marker:
        geom.label = str(marker["label"])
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
        viewer = None
        if markers and render_mode == "rgb_array":
            viewer = self._get_viewer(render_mode)
            if not hasattr(mujoco.MjvGeom(), "texid"):
                viewer._add_marker_to_scene = MethodType(  # noqa: SLF001
                    _add_marker_to_scene_without_texture_fields,
                    viewer,
                )
            for marker in markers:
                viewer.add_marker(**marker)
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
                viewer._markers.clear()  # noqa: SLF001
