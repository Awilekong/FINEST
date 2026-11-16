# Third-party code and asset notices

FINEST's top-level MIT license applies to project-owned code. The copies of upstream licenses listed below remain authoritative for their components. Project renaming does not remove upstream names, copyright statements, or model terms.

| Component | Source record in this checkout | License record |
| --- | --- | --- |
| Panda MJCF and meshes | `assets/mujoco/franka_emika_panda/README.md` describes derivation from Franka robot descriptions | `assets/mujoco/franka_emika_panda/LICENSE` (Apache-2.0) |
| Allegro assets | `assets/mujoco/wonik_allegro/README.md` | `assets/mujoco/wonik_allegro/LICENSE` (SimLab BSD-style redistribution terms) |
| RoboTwin/ACT | `policy/ACT/third_party/robotwin/UPSTREAM.md` | RoboTwin MIT, nested ACT MIT, nested DETR Apache-2.0 licenses are retained |
| Diffusion Policy import | `policy/DP/UPSTREAM.md`; imported from a supplied RoboTwin source ZIP, no immutable upstream revision recorded there | `policy/DP/LICENSE`; nested library licenses remain in `diffusion_policy/` |
| Reactive Diffusion Policy subset | `policy/RDP/rdp_training/SOURCE.md` records upstream revision `824c5e8` and local changes | `policy/RDP/rdp_training/LICENSE` contains several component notices, including model-specific terms; it is not a single blanket MIT grant |
| ViTacFormer and DETR | `policy/ViTacFormer/third_party/UPSTREAM.md` records revision `9f3bfa9a7274edc9b56b275e01e70d192f6dc03b` | Apache-2.0 license files retained in the upstream and DETR directories |
| OpenPI | `policy/pi05/third_party/openpi/VENDORED.md`, revision `15a9616a00943ada6c20a0f158e3adb39df2ccac` | `LICENSE` (Apache-2.0) and `LICENSE_GEMMA.txt` retained |

Upstream documentation may describe robotics systems or model inputs not supported by this release. In particular, FINEST's ViTacFormer adapter is visual-only, and the vendored upstream hardware documentation is not a supported FINEST hardware workflow. External model weights and datasets are not bundled or relicensed by this code release.

## Source records requiring resolution before public redistribution

The repository audit found these concrete gaps. This inventory does not assert that a missing record is permission to redistribute:

- `assets/mujoco/industreal/`: the checked-in mesh tree has no adjacent source/license record. Identify its original distribution and attach the applicable notice or replace the assets with documented sources.
- `factory_gear_assembly_v1/source_manifest.json` under the task asset tree records an earlier project commit and source paths, but does not establish the original upstream rights for the copied gear meshes. Complete that upstream trail.
- `assets/mujoco/table_arena/textures/desktop_random_textures/`: establish the origin and redistribution terms of the supplied texture collection; generated or replacement textures need their own provenance.
- The DP source ZIP record lacks an immutable source revision; add that revision or a content-hash inventory if the original revision cannot be recovered.

Release maintainers must resolve these source-specific records and retain the result with the release candidate. The historical archive preserves provenance evidence; it does not by itself resolve missing upstream notices.
