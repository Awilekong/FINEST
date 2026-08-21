#!/usr/bin/env python3
"""Generate the release MJCF assets used to stabilize table-start connectors."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = REPO_ROOT / "assets" / "mujoco" / "grasp_fixtures"
OUTER_RGBA = "0.08 0.22 0.34 1"
LIP_RGBA = "0.95 0.42 0.10 1"
LIP_VISUAL_THICKNESS_M = 0.00005


@dataclass(frozen=True)
class FixtureSpec:
    fixture_id: str
    compatible_insert_asset_ids: tuple[str, ...]
    backends: tuple[str, ...]
    inner: tuple[float, float]
    wall: float
    height: float
    lip: float = 0.0004
    slot_centers_x: tuple[float, ...] = ()
    upper_inner: tuple[float, float] | None = None
    upper_top: float | None = None
    friction: tuple[float, float, float] = (0.9, 0.03, 0.003)

    @property
    def outer(self) -> tuple[float, float]:
        inner_x = max(self.inner[0], (self.upper_inner or self.inner)[0])
        inner_y = max(self.inner[1], (self.upper_inner or self.inner)[1])
        span_x = (
            max(self.slot_centers_x) - min(self.slot_centers_x)
            if self.slot_centers_x
            else 0.0
        )
        return (
            round(span_x + inner_x + 4.0 * self.wall, 10),
            round(inner_y + 4.0 * self.wall, 10),
        )


SPECS = (
    FixtureSpec(
        "type_c_grasp_fixture_v1",
        (
            "type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v2",
            "type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v3",
        ),
        ("cpu_sb3", "mjlab"),
        (0.0136, 0.0049),
        0.003,
        0.003,
    ),
    FixtureSpec(
        "usb_a_grasp_fixture_v1",
        (
            "usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2",
            "usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v3",
        ),
        ("cpu_sb3", "mjlab"),
        (0.0194, 0.0082),
        0.0035,
        0.008,
    ),
    FixtureSpec(
        "charger_grasp_fixture_v1",
        ("charger_z_v1",),
        ("cpu_sb3",),
        (0.0018, 0.0067),
        0.002,
        0.004,
        lip=0.0003,
        slot_centers_x=(-0.00635, 0.00635),
        upper_inner=(0.003, 0.008),
        upper_top=0.014,
        friction=(0.2, 0.005, 0.0005),
    ),
)


def _number(value: float) -> str:
    return f"{value:.8f}".rstrip("0").rstrip(".")


def _vector(values: tuple[float, ...]) -> str:
    return " ".join(_number(value) for value in values)


def _add_wall_geoms(
    body: ET.Element,
    spec: FixtureSpec,
    name: str,
    position: tuple[float, float, float],
    size: tuple[float, float, float],
) -> None:
    common = {
        "type": "box",
        "pos": _vector(position),
        "size": _vector(size),
    }
    ET.SubElement(
        body,
        "geom",
        {
            "name": name,
            **common,
            "friction": _vector(spec.friction),
            "solref": "0.0015 1",
            "solimp": "0.995 0.999 0.0001",
            "group": "3",
        },
    )
    ET.SubElement(
        body,
        "geom",
        {
            "name": f"{name}_visual",
            **common,
            "material": f"{spec.fixture_id}_outer_mat",
            "contype": "0",
            "conaffinity": "0",
            "density": "0",
            "group": "1",
        },
    )


def _xml(spec: FixtureSpec) -> ET.ElementTree:
    root = ET.Element("mujoco", {"model": spec.fixture_id})
    asset = ET.SubElement(root, "asset")
    for suffix, rgba, specular, shininess in (
        ("outer", OUTER_RGBA, "0.34", "0.42"),
        ("lip", LIP_RGBA, "0.24", "0.32"),
    ):
        ET.SubElement(
            asset,
            "material",
            {
                "name": f"{spec.fixture_id}_{suffix}_mat",
                "rgba": rgba,
                "specular": specular,
                "shininess": shininess,
            },
        )
    body = ET.SubElement(
        ET.SubElement(root, "worldbody"),
        "body",
        {
            "name": f"{spec.fixture_id}_body",
            "mocap": "true",
            "pos": "-0.12 0 0",
        },
    )
    inner_x, inner_y = spec.inner
    outer_x, outer_y = spec.outer
    half_height = spec.height / 2.0
    slot_centers = spec.slot_centers_x or (0.0,)
    for slot_index, center_x in enumerate(slot_centers):
        prefix = f"slot_{slot_index}_" if spec.slot_centers_x else ""
        walls = (
            (
                "wall_x_pos",
                (
                    center_x + inner_x / 2.0 + spec.wall,
                    0.0,
                    half_height,
                ),
                (spec.wall, outer_y / 2.0, half_height),
            ),
            (
                "wall_x_neg",
                (
                    center_x - inner_x / 2.0 - spec.wall,
                    0.0,
                    half_height,
                ),
                (spec.wall, outer_y / 2.0, half_height),
            ),
            (
                "wall_y_pos",
                (
                    center_x,
                    inner_y / 2.0 + spec.wall,
                    half_height,
                ),
                (inner_x / 2.0, spec.wall, half_height),
            ),
            (
                "wall_y_neg",
                (
                    center_x,
                    -inner_y / 2.0 - spec.wall,
                    half_height,
                ),
                (inner_x / 2.0, spec.wall, half_height),
            ),
        )
        for suffix, position, size in walls:
            _add_wall_geoms(
                body,
                spec,
                f"{spec.fixture_id}_{prefix}{suffix}",
                position,
                size,
            )
        if spec.upper_inner is not None and spec.upper_top is not None:
            upper_x, upper_y = spec.upper_inner
            upper_half_height = (spec.upper_top - spec.height) / 2.0
            upper_z = spec.height + upper_half_height
            upper_walls = (
                (
                    "upper_wall_x_pos",
                    (
                        center_x + upper_x / 2.0 + spec.wall,
                        0.0,
                        upper_z,
                    ),
                    (spec.wall, upper_y / 2.0 + 2.0 * spec.wall, upper_half_height),
                ),
                (
                    "upper_wall_x_neg",
                    (
                        center_x - upper_x / 2.0 - spec.wall,
                        0.0,
                        upper_z,
                    ),
                    (spec.wall, upper_y / 2.0 + 2.0 * spec.wall, upper_half_height),
                ),
                (
                    "upper_wall_y_pos",
                    (
                        center_x,
                        upper_y / 2.0 + spec.wall,
                        upper_z,
                    ),
                    (upper_x / 2.0, spec.wall, upper_half_height),
                ),
                (
                    "upper_wall_y_neg",
                    (
                        center_x,
                        -upper_y / 2.0 - spec.wall,
                        upper_z,
                    ),
                    (upper_x / 2.0, spec.wall, upper_half_height),
                ),
            )
            for suffix, position, size in upper_walls:
                _add_wall_geoms(
                    body,
                    spec,
                    f"{spec.fixture_id}_{prefix}{suffix}",
                    position,
                    size,
                )
    lip_half_height = LIP_VISUAL_THICKNESS_M / 2.0
    lip_z = (spec.upper_top or spec.height) + lip_half_height
    lip_inner_x, lip_inner_y = spec.upper_inner or spec.inner
    for center_x in slot_centers:
        lips = (
            (
                (
                    center_x + lip_inner_x / 2.0 + spec.lip,
                    0.0,
                    lip_z,
                ),
                (spec.lip, lip_inner_y / 2.0 + spec.lip, lip_half_height),
            ),
            (
                (
                    center_x - lip_inner_x / 2.0 - spec.lip,
                    0.0,
                    lip_z,
                ),
                (spec.lip, lip_inner_y / 2.0 + spec.lip, lip_half_height),
            ),
            (
                (
                    center_x,
                    lip_inner_y / 2.0 + spec.lip,
                    lip_z,
                ),
                (lip_inner_x / 2.0, spec.lip, lip_half_height),
            ),
            (
                (
                    center_x,
                    -lip_inner_y / 2.0 - spec.lip,
                    lip_z,
                ),
                (lip_inner_x / 2.0, spec.lip, lip_half_height),
            ),
        )
        for position, size in lips:
            ET.SubElement(
                body,
                "geom",
                {
                    "type": "box",
                    "pos": _vector(position),
                    "size": _vector(size),
                    "material": f"{spec.fixture_id}_lip_mat",
                    "contype": "0",
                    "conaffinity": "0",
                    "density": "0",
                    "group": "1",
                },
            )
    ET.indent(root, space="  ")
    return ET.ElementTree(root)


def _metadata(spec: FixtureSpec) -> dict[str, object]:
    wall_suffixes = ("wall_x_pos", "wall_x_neg", "wall_y_pos", "wall_y_neg")
    if spec.upper_inner is not None:
        wall_suffixes += (
            "upper_wall_x_pos",
            "upper_wall_x_neg",
            "upper_wall_y_pos",
            "upper_wall_y_neg",
        )
    suffixes = (
        tuple(
            f"slot_{slot_index}_{suffix}"
            for slot_index in range(len(spec.slot_centers_x))
            for suffix in wall_suffixes
        )
        if spec.slot_centers_x
        else wall_suffixes
    )
    return {
        "schema_version": "0.1",
        "fixture_id": spec.fixture_id,
        "compatible_insert_asset_ids": list(spec.compatible_insert_asset_ids),
        "supported_backends": list(spec.backends),
        "xml_path": (
            f"assets/mujoco/grasp_fixtures/{spec.fixture_id}/"
            f"{spec.fixture_id}.xml"
        ),
        "inner_size_m": list(spec.inner),
        "outer_size_m": list(spec.outer),
        "support_height_m": spec.upper_top or spec.height,
        "appearance": {
            "outer_rgba": [float(value) for value in OUTER_RGBA.split()],
            "lip_rgba": [float(value) for value in LIP_RGBA.split()],
            "lip_visual_thickness_m": LIP_VISUAL_THICKNESS_M,
        },
        "names": {
            "body": f"{spec.fixture_id}_body",
            "collision_geoms": [
                f"{spec.fixture_id}_{suffix}" for suffix in suffixes
            ],
            "visual_geoms": [
                f"{spec.fixture_id}_{suffix}_visual" for suffix in suffixes
            ],
        },
        "generated_by": "script.asset.generate_grasp_fixtures",
    }


def generate(output_root: Path) -> None:
    for spec in SPECS:
        output = output_root / spec.fixture_id
        output.mkdir(parents=True, exist_ok=True)
        _xml(spec).write(
            output / f"{spec.fixture_id}.xml",
            encoding="utf-8",
            xml_declaration=True,
        )
        with (output / "metadata.yaml").open("w", encoding="utf-8") as handle:
            yaml.safe_dump(_metadata(spec), handle, sort_keys=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    generate(parser.parse_args().output_root)


if __name__ == "__main__":
    main()
