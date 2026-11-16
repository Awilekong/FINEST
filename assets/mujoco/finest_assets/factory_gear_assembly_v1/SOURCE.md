# Factory gear asset source and conversion trail

These assets are the project's converted Isaac Factory GearMesh assembly. This record separates historical source declarations, verified local continuity, and upstream comparison limits.

## Recorded conversion chain

1. Historical project document `2032fcc3d096d4c0b1264e637d16580f73b77d34:docs/gear_ass/2026-07-13-gear-assembly-assets.md` identifies “Isaac-derived Factory GearMesh” and the input `../xuan/transfer/gear_mesh_hole_rplus_2mm.xml`, with visual meshes from `../xuan/transfer/assets/visual/`. The same commit's `gear_assembly_handoff.md` describes conversion from Isaac. Those local transfer files are not available in this checkout.
2. Commit `669f8af02ee6ee2b84650b4c7739b9b374e5d3da` introduced the four converted OBJ files under `dexjoco/dexjoco/sim/envs/xmls/gear_assembly/visual/`. Their blobs remain identical at the source snapshot `a5053d549a65870f1fc9175822ebacf491a4de97` used by [source_manifest.json](source_manifest.json).
3. Each current OBJ equals its file at that source snapshot with exactly one final newline removed. All vertex and face lines are unchanged. The source manifest lists the MJCF integration changes; FINEST renaming does not change the mesh geometry.

| File | Historical converted Git blob | Current Git blob | Current SHA-256 |
| --- | --- | --- | --- |
| `gear_base.obj` | `47b78fd39504c575fdcb2601a05464813fc40b43` | `e9a8e3d2d8591268153fb67890a440b9ac68fb47` | `1045759980f8b51251d3d269424caf5a490a8a7dcfff3436221e5e12973a425a` |
| `gear_small.obj` | `ba4289ab2d1c59bad9f755dc8f8a4ae977e16b5f` | `dfa243b9898ea3666839ce8a04eaaf58e5d5a3dd` | `540154d27ac9926476ad54b2525e86e6aacfa5bd91054aeddb58c832280825d9` |
| `gear_medium.obj` | `46fdbd2922b4ec78532ec53900f5cc8bb46e9618` | `1191c99123fb06d866dfb8947e5a21e2e3e93554` | `e605c8b577228b380a5d8d701c641850a0352bf8354069bd0b90a57f3a471ebe` |
| `gear_large.obj` | `dd8e5952ab05cb6e38d6b56f8e0830ee5501d68f` | `826bba7d8b58b7eb21a13e1d83d3cc778cc0b824` | `09c228ace62310894188969477a553fedd02357f1d5cc0514c8dd73b03e8ccc6` |

## Official source and notices

The official [IsaacLab Factory task configuration](https://github.com/isaac-sim/IsaacLab/blob/a9c1eb5de328c61e285532d72cb6164b9d0c16f0/source/isaaclab_tasks/isaaclab_tasks/contrib/factory/factory_tasks_cfg.py) names the four upstream USD assets `Factory/factory_gear_base.usd`, `factory_gear_small.usd`, `factory_gear_medium.usd`, and `factory_gear_large.usd`. It defines the same medium-gear insertion between small and large neighbors. Its small/medium/large shaft X offsets are 0.05075, 0.02025, and -0.03025 m, which match the local neighbor body positions and target offset relative to the base. This supports the recorded source family; it is not a byte comparison with the original USDs.

The adjacent [LICENSE.factory.txt](LICENSE.factory.txt) and [factory-acknowledgments.txt](factory-acknowledgments.txt) are copied without changes from the official IsaacLab [asset license](https://github.com/isaac-sim/IsaacLab/blob/a9c1eb5de328c61e285532d72cb6164b9d0c16f0/docs/licenses/assets/factory-license.txt) and [acknowledgment](https://github.com/isaac-sim/IsaacLab/blob/a9c1eb5de328c61e285532d72cb6164b9d0c16f0/docs/licenses/assets/factory-acknowledgments.txt) at that pinned commit. The notice states BSD-3-Clause terms for the custom base plate and credits NIST for gears and shafts with clearance modifications. The [NIST assembly project](https://www.nist.gov/el/intelligent-systems-division-73500/robotic-grasping-and-manipulation-assembly/assembly) is the source named by that acknowledgment. The upstream attribution is retained; project MIT branding does not replace it.

## Evidence limits

The original USD asset release/version and conversion script were not preserved. The OBJ header identifies Trimesh export, but does not establish those missing inputs. The converted files do **not** have identical hashes to IsaacGymEnvs' published Factory/IndustReal OBJ files; neither naming similarity nor shared dimensions is presented as proof of identical geometry. The current base has a 150 by 75 by 25 mm bounding box, consistent in size with the published IndustReal base after a Z-origin shift, but uses a different mesh representation.

This release retains the documented Isaac source declaration, verified continuity of the converted meshes, and official Factory notices. A byte-reproducible USD-to-OBJ conversion remains an archival provenance limitation; do not label these files as unmodified upstream downloads. Any future asset replacement must preserve or deliberately revise the task's collision contract and rerun runtime validation.
