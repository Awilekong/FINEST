from __future__ import annotations

from typing import Any, Optional, Sequence

import mujoco
import numpy as np
from gymnasium.envs.mujoco.mujoco_rendering import (
    BaseRender,
    MujocoRenderer as GymnasiumMujocoRenderer,
)


def _compat_add_marker_to_scene(self: BaseRender, marker: dict) -> None:
    """Version-safe ``_add_marker_to_scene``.

    Gymnasium's implementation unconditionally sets ``texid``/``texuniform``/
    ``texrepeat`` on the geom, but MuJoCo>=3.2 removed those fields from
    ``MjvGeom`` (folded into ``matid``). Guard every texture attribute with
    ``hasattr`` so overlay markers render on both old and new MuJoCo.
    """
    if self.scn.ngeom >= self.scn.maxgeom:
        raise RuntimeError("Ran out of geoms. maxgeom: %d" % self.scn.maxgeom)

    g = self.scn.geoms[self.scn.ngeom]
    # default values.
    g.dataid = -1
    g.objtype = mujoco.mjtObj.mjOBJ_UNKNOWN
    g.objid = -1
    g.category = mujoco.mjtCatBit.mjCAT_DECOR
    for _attr, _value in (("texid", -1), ("texuniform", 0), ("matid", -1)):
        if hasattr(g, _attr):
            setattr(g, _attr, _value)
    if hasattr(g, "texrepeat"):
        g.texrepeat[0] = 1
        g.texrepeat[1] = 1
    g.emission = 0
    g.specular = 0.5
    g.shininess = 0.5
    g.reflectance = 0
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.size[:] = np.ones(3) * 0.1
    g.mat[:] = np.eye(3)
    g.rgba[:] = np.ones(4)
    # Reset the label too: the geom slot is reused across frames, so a marker
    # without an explicit "label" would otherwise inherit stale/uninitialized
    # bytes and MuJoCo would render them as garbled floating text.
    g.label = ""

    for key, value in marker.items():
        if isinstance(value, (int, float, mujoco._enums.mjtGeom)):
            setattr(g, key, value)
        elif isinstance(value, (tuple, list, np.ndarray)):
            attr = getattr(g, key)
            attr[:] = np.asarray(value).reshape(attr.shape)
        elif isinstance(value, str):
            assert key == "label", "Only label is a string in mjtGeom."
            if value is None:
                g.label[0] = 0
            else:
                g.label = value
        elif hasattr(g, key):
            raise ValueError(
                "mjtGeom has attr {} but type {} is invalid".format(key, type(value))
            )
        else:
            raise ValueError("mjtGeom doesn't have field %s" % key)

    self.scn.ngeom += 1


# Apply once at import so every offscreen/onscreen viewer picks up the fix.
BaseRender._add_marker_to_scene = _compat_add_marker_to_scene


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
            # Gymnasium never clears ``_markers`` after rendering, so markers
            # accumulate across frames/cameras and eventually overflow the
            # scene geom budget. Reset before appending this frame's markers.
            viewer._markers.clear()
            for marker in markers:
                viewer.add_marker(**marker)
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
