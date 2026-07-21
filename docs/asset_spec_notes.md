# InsertJoco Asset Spec Notes

This document explains the design choices behind
`configs/assets/asset_spec.yaml`. The YAML file is intended to stay
machine-readable and generator-focused; reference material, rationale, and
future implementation notes live here.

## What The Spec Defines

`asset_spec.yaml` is the source of truth for programmatically generating
InsertJoco insertion assets. It defines:

- the supported shape set;
- the clearance levels;
- the length units and MuJoCo export scaling;
- the base peg/socket dimensions;
- the collision strategy for each shape;
- the expected output locations and file types;
- the validation checks each generated variant must pass.

It does not define training settings, policy observations, environment
randomization, or development task order.

## References Used

### Local InsertJoco Assets

The current InsertJoco assets are the primary runtime target:

- `dexjoco/dexjoco/sim/envs/xmls/industreal_round_peg_8mm.xml`
- `dexjoco/dexjoco/sim/envs/xmls/industreal_tray_insert_round_peg_8mm.xml`
- `dexjoco/dexjoco/sim/envs/panda_bimanual_assembly_env.py`

The important pattern is the separation between visual and collision geometry.
The round peg uses a visual mesh for appearance and a primitive cylinder for
collision. The socket uses a visual mesh for appearance and simple base, wall,
and bottom-contact geoms for collision. The generated assets should follow this
same pattern.

The current asset name says `8mm`, but the MuJoCo collision dimensions are
approximately 4.5 times larger. For compatibility with the current Panda scene
and grasping scale, the draft spec keeps `sim_scale: 4.5`. A future benchmark
cleanup can switch to exact SI dimensions if the environment and grasps are
retuned together.

## Dimension Audit

The current spec is calibrated first against local InsertJoco dimensions, then
checked against external insertion-asset references. The result is:

- local InsertJoco supports the current 8 mm nominal peg family and 4.5
  simulation scale;
- tactile_envs supports the wall-piece collision approach, but its example
  shapes are much larger, around 30 mm cross-section;
- IsaacGymInsertion / Factory assets provide useful clearance examples, but not
  the requested clearance ladder;
- IndustRealKit supports real-world 0.5-0.6 mm clearance as a physically
  meaningful reference range;
- USB-A and Type-C now have generated short-plug profiles with visual shell,
  tongue, and contact-pad details; a later CAD/standards pass can replace them
  if the benchmark needs connector-faithful latch and receptacle internals.

### Local InsertJoco Dimensions

The local `industreal_round_peg_8mm` visual OBJ has an unscaled bounding box of
approximately `7.986 x 7.986 x 50.0 mm`. The XML applies `scale="4.5 4.5 4.5"`,
so the visual appears in MuJoCo at approximately
`35.937 x 35.937 x 225.0 mm`.

The peg collision cylinder has:

```text
radius = 0.01785 m
diameter = 0.03570 m
half_length = 0.0675 m
full_length = 0.1350 m
```

Dividing by `sim_scale = 4.5`, this corresponds to:

```text
nominal diameter ~= 7.93 mm
nominal insertable length = 30.0 mm
```

The upper collision geom in the local XML is a box, not an enlarged handle:

```text
upper box half-size x/y = 0.01785 m
lower cylinder radius = 0.01785 m
```

So the upper segment has the same x/y bounding width as the insertable segment.
The generated spec therefore keeps `handle_profile_scale = 1.0`; larger handle
profiles would need to be justified as a new benchmark design choice rather than
as a local InsertJoco match.

Triangle later became a justified exception for RL grasp realism. With a
profile-shaped triangular handle, a real parallel gripper force can push the peg
sideways during reset; the earlier `gripper_force_limit=0` workaround solved the
training issue but did not look like physical grasping. The formal triangle
assets therefore keep the insertable segment and socket hole triangular, but use
a circular/cylindrical grasp handle at the same nominal handle scale.

Connector assets are another exception to this local round-peg match. Following
the UniVTAC HDMI task pattern, where the grasped object is a complete connector
asset (`HDMI.usd`) and the target is a fixed slot asset (`HDMISlot.usd`), the
generated USB-A and Type-C pegs are modeled as two-part short plugs: a metal
insertable front shell plus a slightly larger rear body for grasping/appearance.

The socket XML similarly maps cleanly back to the current spec:

| Field | XML value in MuJoCo | Nominal value after /4.5 |
| --- | ---: | ---: |
| base plate size | `0.18 x 0.18 m` | `40 x 40 mm` |
| base plate thickness | `0.0135 m` | `3.0 mm` |
| wall height | `0.1125 m` | `25.0 mm` |
| wall thickness | `0.0360 m` | `8.0 mm` |
| socket bottom contact thickness | `0.0020 m` | `0.44 mm` |
| legacy socket site z | `0.0270 m` | `6.0 mm` |

Based on this audit, `bottom_contact_thickness_mm` was adjusted from `1.0` to
`0.45`. The old single `socket_site_z_mm` field was replaced by explicit
socket sites:

| Site | Meaning | Nominal z |
| --- | --- | ---: |
| `entry_site` | socket opening center | `28.0 mm` |
| `bottom_site` | bottom-contact center | `3.225 mm` |

The `entry_site` is computed as `base_plate_thickness + wall_height`. The
`bottom_site` is computed as
`base_plate_thickness + bottom_contact_thickness / 2`, because MuJoCo box geoms
are positioned by their center.

## Socket Outer Shape Policy

The spec separates the socket's outer fixture from the insertion hole:

```yaml
socket:
  outer_style: rectangular_tray
  visual_strategy: base_plate_with_rectangular_fixture_visual
  fixture_visual_size_mm: [28.0, 28.0]
```

`outer_style: rectangular_tray` means the socket sits on a square/rectangular
tray or fixture whose outside footprint is defined by `base_plate_size_mm`. The
visible raised fixture is a smaller rectangular body around the functional
hole, so the hole remains directly inspectable in MuJoCo front/top/env renders
without making the whole base look like one solid block. The inner hole still
follows the selected profile: circle, square, triangle, pentagon, octagon,
USB-A, or Type-C. This is closer to Factory, IndustRealKit, UniVTAC, and
DexJoCo-style assets than a pure profile-offset ring floating by itself,
because real insertion fixtures usually have a tray or product body outside the
functional hole.

Collision remains decomposed into base, wall pieces, and bottom contact geoms.
The wall pieces track the inner hole boundary so that MuJoCo contact stays
stable and the requested clearance remains measurable. The rectangular fixture
visual can be a mesh because it has no contact response; the collision mesh does
not rely on one non-convex socket-with-hole geom.

There is also an optional comparison/debug strategy:

```text
base_plate_with_profile_ring_visual
```

This uses a profile-shaped raised wall around the profile-shaped hole. It is
useful for visual comparison and debugging, but it is not the default benchmark
style.

The previous profile-offset appearance is kept as an implementation option
(`profile_offset_ring`) for debugging, but it is not the default benchmark
style.

### tactile_envs

Repository: <https://github.com/carlosferrazza/tactile_envs>

This is the closest MuJoCo-native reference for tactile insertion assets. It
contains insertion assets such as square, triangle, rectangle, rhombus, and
trapezoidal profiles, with wall-piece-style collision modeling. It informs the
regular-shape collision strategy in the spec.

Its socket region is modeled as a set of separate wall meshes such as
`triangle_wall1.stl` through `triangle_wall4.stl` and `square_wall1.stl`
through `square_wall4.stl`, rather than one monolithic socket-with-hole mesh.
This supports the generated benchmark's collision-side wall-piece strategy.

The `scene.xml` in tactile_envs sets insertion mesh scale to
`0.001 0.001 0.001`, indicating that the authored STL units are millimeters and
MuJoCo receives meters. Example mesh bounding boxes are:

| Asset | Authored bbox | MuJoCo bbox after 0.001 scale |
| --- | ---: | ---: |
| `square.stl` | `30 x 30 x 30` | `0.030 x 0.030 x 0.030 m` |
| `triangle.stl` | `30 x 25.98 x 30` | `0.030 x 0.02598 x 0.030 m` |
| `rectangle.stl` | `20 x 10 x 30` | `0.020 x 0.010 x 0.030 m` |
| `square_wall1.stl` | `56.25 x 23.75 x 26` | `0.05625 x 0.02375 x 0.026 m` |

These dimensions are not copied into InsertJoco because they do not match the
current 8 mm nominal family, but they validate the millimeter-authoring and
wall-piece strategy.

### IsaacGymInsertion / Factory Assets

Repository: <https://github.com/osheraz/IsaacGymInsertion>

This project is useful for shape families and dimension metadata. It includes
round, square, triangle, hexagon, trapezoid, and ellipse insertion assets with
OBJ/URDF/YAML-style organization. It is not used as direct MuJoCo MJCF, but it
is a good reference for how to record peg/hole dimensions and clearances.

Its shape assets are generally single hole meshes, for example square, hexagon,
triangle, and ellipse hole OBJs. Their outer silhouette is usually a rectangular
or square block, while the internal cutout carries the functional insertion
profile. This supports keeping `hole_profile` and `socket_outer_style`
conceptually separate.

The Factory-style YAML metadata gives explicit peg and hole dimensions. A few
representative total clearances are:

| Asset pair | Peg size | Hole size | Total clearance |
| --- | ---: | ---: | ---: |
| round 16 mm | `15.983 mm` diameter | `16.500 mm` diameter | `0.517 mm` |
| rectangular 16 mm | `15.957 x 9.910 mm` | `16.218 x 10.158 mm` | `0.261 / 0.248 mm` |
| square 32 mm | `31.914 x 29.730 mm` | `32.436 x 30.473 mm` | `0.522 / 0.743 mm` |
| hexagon | `34.640 x 40.000 mm` | `35.740 x 41.100 mm` | `1.100 / 1.100 mm` |
| trapezoid | `30.000 x 60.000 mm` | `31.100 x 61.100 mm` | `1.100 / 1.100 mm` |

This validates that total-clearance values around `0.25-1.1 mm` are common in
existing insertion assets, while the requested InsertJoco ladder intentionally
extends both easier (`2.0 mm`) and much harder (`0.01-0.1 mm`) regimes.

### UniVTAC

Repository: <https://github.com/univtac/UniVTAC>

UniVTAC is useful for connector-style, contact-rich insertion tasks such as
HDMI, hole, and tube tasks. Its assets are USD/Isaac-oriented, so they are not
directly imported into MuJoCo. The spec treats USB-A and Type-C as generated
connector profiles with decomposed collision pieces.

The insertion tasks load complete USD slot assets, such as `HDMISlot.usd`,
`TestTubeHoleSlot.usd`, and `TestTubeSlot.usd`, plus the object being inserted.
The task code separates slot/object actors, but does not expose a parametric
inner/outer socket model. This is another reason to keep our formal spec
explicit about which part is the fixture body and which part is the functional
hole.

### IndustRealKit

Repository: <https://github.com/NVlabs/industrealkit>

IndustRealKit is useful for physical assembly assets, CAD/STL/OBJ organization,
and discussion of real-world clearances. It is a reference for asset realism,
not a complete source for the requested clearance ladder.

Its peg-and-hole assets and electrical connector assets are tray/fixture
oriented. For example, connector tasks use plug trays and socket trays; the
socket is press-fit into a tray. This is closer to a rectangular fixture body
around a functional insertion region than to a ring whose exterior simply
follows the hole profile.

The IndustRealKit README reports measured diametral clearance of approximately
`0.5-0.6 mm` between printed mating parts. It also states that changing
clearance requires modifying CAD dimensions. This supports treating the
requested clearance ladder as programmatically generated variants rather than
expecting all variants to exist in released assets.

The GitHub-hosted STL/OBJ files are stored through Git LFS, so direct raw
downloads expose pointer files rather than full mesh contents in this workspace.
For this audit, IndustRealKit is used for documented physical clearance and
asset organization, not direct mesh measurements.

### Connector Assets

UniVTAC includes HDMI insertion assets and tasks, but no released USB-A or
Type-C asset was found in its tree. IsaacGymEnvs Factory includes USB URDF
stubs referencing `factory_usb_plug_*` and `factory_usb_socket_*` meshes, and
its documentation states that electrical connector meshes are unavailable due
to licensing restrictions.

The current USB-A and Type-C assets are therefore generated procedurally rather
than imported from external meshes. They model the insertion-relevant outer
envelope for collision, plus visual-only shell/tongue/contact-pad details for
RGB inspection:

| Shape | Simplified profile | Nominal profile dimensions |
| --- | --- | ---: |
| `usb_a` | rounded rectangle | `12.0 x 4.5 mm`, corner radius `0.5 mm` |
| `type_c` | capsule / rounded rectangle | `8.4 x 2.6 mm`, corner radius `1.3 mm` |

The recommended connector variant suffix is `rect_fixture_connector_plug`.
Compared with the earlier `rect_fixture_detail_visual` exploratory assets, this
version uses short plug-like lengths rather than the regular 30 mm insertable
rod length:

| Shape | Insertable length | Rear body length | Total length | Socket wall height |
| --- | ---: | ---: | ---: | ---: |
| `usb_a` | `14.0 mm` | `6.0 mm` | `20.0 mm` | `12.0 mm` |
| `type_c` | `7.0 mm` | `5.0 mm` | `12.0 mm` | `6.2 mm` |

The connector socket wall height is intentionally slightly shorter than the
insertable front length. This keeps the metal front inside the socket after
insertion while leaving the larger rear body / handle visible above the fixture
rim.

The rear body is intentionally larger only in the visual mesh:

| Shape | Rear body visual scale | Rear body collision scale |
| --- | ---: | ---: |
| `usb_a` | `1.20x` | `1.00x` |
| `type_c` | `1.25x` | `1.00x` |

Keeping rear-body collision at `1.00x` preserves the current outer-profile
insertion and bottom-contact success semantics. If the larger rear body also
collided with the socket walls, it could create a separate shoulder-stop task
instead of the current front-shell insertion task.

For connector profiles, clearance is implemented as a 2D outward offset of the
socket boundary. The current connector baseline uses a single `0.5 mm`
clearance, which increases the socket width and height by `0.5 mm` total and
increases the profile corner radius by `0.25 mm`.

This is intentionally not a full USB mechanical standard implementation. The
default generated peg is a solid convex outer-profile prism, and the generated
socket uses wall pieces around the matching profile-shaped opening.

Generate the current connector batch with:

```bash
python scripts/generate_insert_assets_rectangular_fixture.py \
  --shape all_connectors \
  --all-clearances \
  --asset-id-suffix rect_fixture_connector_plug \
  --connector-visual-detail shell
```

This keeps the same collision model but replaces the peg insertable visual with
a metal shell, an internal tongue, and visual-only contact pads. USB-A uses an
offset peg tongue and one-sided contacts; Type-C uses a centered peg tongue and
two-sided contacts. The socket also gets a visual-only internal tongue, visible
in MuJoCo `top.png` renders and environment renders. The collision peg remains
the solid outer envelope and is rendered transparent in the shell-detail
variant so that the hollow connector visual is visible. This gives RGB images a
more connector-like appearance without changing the contact benchmark yet.

The earlier suffix `rect_fixture_detail_visual` is kept only as a comparison
version. It used the regular peg-style long insert/handle dimensions and should
not be the default connector benchmark asset.

Internal connector tongues, hollow shell details, latch holes, and electrical
contacts can become physical collision pieces later. If they do, they should be
added as separate convex geoms rather than one non-convex connector mesh.

UniVTAC's HDMI task is still a useful reference for connector-style insertion
protocols: the task separates an inserted connector actor from a fixed slot
actor and evaluates success by relative pose/orientation. Its released assets
are USD/Isaac assets (`HDMI.usd`, `HDMISlot.usd`) rather than MJCF/STL meshes,
so they are not imported directly into this MuJoCo asset pipeline.

### MuJoCo Documentation

Reference: <https://mujoco.readthedocs.io/en/stable/XMLreference.html>

MuJoCo can load mesh assets such as STL, OBJ, and MSH. However, high-precision
socket collision should not depend on one non-convex mesh with a hole. The spec
therefore requires collision geoms to be primitive, convex, or decomposed into
wall pieces.

## Clearance Meaning

The spec uses `clearance` as insertion gap, not manufacturing tolerance.

```text
clearance = socket_inner_profile_size - peg_outer_profile_size
```

For a circular profile this means:

```text
clearance = socket_diameter - peg_diameter
```

For regular polygons the spec uses `inradius_diameter`, equivalent to
twice the apothem. This makes square, triangle, pentagon, and octagon variants
comparable: a clearance level offsets each inward-facing socket boundary by
`clearance / 2`.

Manufacturing tolerance, such as `8.00 +/- 0.02 mm`, is a different concept and
can be added later as dimension randomization around the nominal geometry.

## Collision Strategy

For regular polygon profiles, the socket collision should be built from wall
pieces. A square hole uses four wall pieces, a pentagon uses five, and an
octagon uses eight. A circular socket uses tangent wall pieces. The generated
circle wall polygon is circumscribed around the requested socket radius so that
the inner wall edges, not the polygon vertices, define the requested clearance.

For connector profiles, the visual mesh can be more detailed, but collision
should still be decomposed into convex pieces. The current generated USB-A and
Type-C assets use a convex outer-profile peg mesh plus socket wall pieces and
bottom contact. The `rect_fixture_connector_plug` connector assets add visual
shell/tongue/contact-pad details only; they do not add tongue collision. If
internal tongues are added later, they should be separate convex collision geoms
rather than one non-convex socket mesh.

The bottom-contact geom is intentionally part of the spec because the current
InsertJoco success condition checks contact between the peg collision geom and
the socket bottom-contact geom.

## Preview Strategy

Generated assets include three kinds of preview:

- MuJoCo `front.png` and `top.png` renders for checking that the MJCF, visual
  geoms, materials, and cameras load correctly;
- a geometry-only `profile.png` that draws the peg cross-section, socket inner
  profile, wall pieces, and a centered peg fit overlay directly from the
  generated dimensions.
- for connector shell-detail assets, a geometry-only `tip.png` that draws the
  connector end face without MuJoCo perspective distortion.

The geometry-only preview is the more reliable check for profile shape and
clearance, because it is not affected by MuJoCo lighting, perspective, or
hidden collision group settings.

For connector assets, `tip.png` and `top.png` answer different questions:

- `tip.png` is a synthetic end-face drawing of the insertable connector front.
  It is the right image for inspecting the USB-A offset tongue, the Type-C
  centered tongue, and the small yellow contact pads.
- `top.png` is a MuJoCo scene render from above. Because the peg stands upright
  in the preview scene, the visible peg silhouette in `top.png` is the top of
  the rear body, not the connector's insertion face. The socket hole in
  `top.png` does show the socket's visual-only internal tongue.

For connector `profile.png`, the left object is the peg end profile and the
right object is the socket opening profile. The right-side socket no longer
overlays the peg tongue; it shows only the socket's own internal tongue, so
USB-A has one offset peg tongue on the left and one opposite-side socket tongue
on the right.

The small yellow rectangles in `tip.png` and on the connector mesh are
visual-only metal contact pads. They are meant to cue the gold/brass contacts
seen on real connectors, but they currently have `contype=0` and
`conaffinity=0`, so they do not participate in MuJoCo contact.

`top_raw.png` is also written for audit. With both current visual strategies,
`top.png` is the direct MuJoCo render and should match the raw image rather than
relying on a post-process overlay.

## Validation Workflow

Generated assets can be checked with:

```bash
conda run -n insertjoco python scripts/validate_insert_assets.py
```

The validator reads each variant's `metadata.yaml`, loads both the asset MJCF
and preview scene in MuJoCo, checks that preview PNGs exist, then evaluates
three contact configurations:

- centered peg inside the socket: no side-wall contact is expected;
- peg laterally offset by `1.2 * clearance / 2`: side-wall contact is expected;
- peg placed at the bottom-contact height: contact with the socket
  bottom-contact geom is expected.

Reports are written to `docs/reports/insert_asset_validation/` as YAML and CSV.

The active regular profile batch contains 35 variants: five shapes (`circle`,
`square`, `triangle_upright`, `pentagon`, and `octagon`) across seven clearance
levels (`2`, `1`, `0.5`, `0.1`, `0.05`, `0.02`, and `0.01 mm`). The legacy
`triangle_inverted` profile remains available through an explicit shape selector,
but bulk selectors exclude it because socket yaw randomization already covers the
equivalent in-plane rotation.

The Panda InsertJoco environment accepts `asset_id` for generated assets. For
example:

```python
from dexjoco.sim.envs.panda_bimanual_assembly_env import PandaSingleAssemblyGymEnv

env = PandaSingleAssemblyGymEnv(asset_id="square_clearance_1mm")
```

When `asset_id` is provided, the environment generates an asset-specific arena
XML under `dexjoco/dexjoco/sim/envs/xmls/generated_insert_arenas/`, reads body
and geom names from that variant's `metadata.yaml`, and keeps the old hard-coded
round-peg path unchanged when `asset_id` is omitted.

## Integration Notes

The current environment code hard-codes names such as
`industreal_round_peg_8mm` and
`industreal_tray_insert_round_peg_8mm_bottom_contact`. Generated assets will
need either:

- compatibility aliases that preserve the current hard-coded names for one
  selected asset; or
- an environment refactor that accepts an `asset_id` and reads body, joint,
  geom, and site names from generated metadata.

The second option is cleaner for a benchmark with many shapes and clearances.

Current observation naming also has one confusing field: `gripper_pose` is
actually gripper opening width, not an end-effector pose. Future documentation
or code should call it `gripper_width`.
