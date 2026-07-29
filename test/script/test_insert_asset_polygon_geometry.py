from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from script.asset.generate_insert_assets import (
    offset_polygon_vertices,
    polygon_signed_area,
    profile_wall_box_specs,
    simple_polygon_vertices,
)


def _l_shape() -> dict[str, object]:
    return {
        "id": "l_shape",
        "profile_vertices_mm": [
            [-10.0 / 3.0, -10.0 / 3.0],
            [14.0 / 3.0, -10.0 / 3.0],
            [14.0 / 3.0, 2.0 / 3.0],
            [2.0 / 3.0, 2.0 / 3.0],
            [2.0 / 3.0, 14.0 / 3.0],
            [-10.0 / 3.0, 14.0 / 3.0],
        ],
    }


def test_simple_polygon_vertices_preserve_l_shape_dimensions() -> None:
    vertices = simple_polygon_vertices(_l_shape(), scale=1.5)
    assert vertices.shape == (6, 2)
    assert polygon_signed_area(vertices) > 0.0
    np.testing.assert_allclose(np.ptp(vertices, axis=0), [0.012, 0.012])


def test_outward_offset_enlarges_convex_and_concave_l_shape_edges() -> None:
    vertices = simple_polygon_vertices(_l_shape(), scale=1.5)
    offset = offset_polygon_vertices(vertices, 0.00005)
    assert offset.shape == vertices.shape
    assert polygon_signed_area(offset) > polygon_signed_area(vertices)
    np.testing.assert_allclose(np.ptp(offset, axis=0), [0.0121, 0.0121])
    np.testing.assert_allclose(offset[3], vertices[3] + [0.00005, 0.00005])


def test_concave_wall_extension_stays_outside_the_l_profile() -> None:
    vertices = offset_polygon_vertices(
        simple_polygon_vertices(_l_shape(), scale=1.5), 0.00005
    )
    wall_specs = profile_wall_box_specs(vertices, 0.012, 0.0, 0.0375)
    reentrant_horizontal_center, reentrant_horizontal_half_size, _ = wall_specs[2]
    reentrant_vertical_center, reentrant_vertical_half_size, _ = wall_specs[3]
    assert np.isclose(
        reentrant_horizontal_center[0] - reentrant_horizontal_half_size[0],
        vertices[3, 0],
    )
    assert np.isclose(
        reentrant_vertical_center[1] - reentrant_vertical_half_size[0],
        vertices[3, 1],
    )
