# Third-party code and asset notices

FINEST's top-level MIT license applies to project-owned code. The copies of upstream licenses listed below remain authoritative for their components. Project renaming does not remove upstream names, copyright statements, or model terms.

| Component | Source record in this checkout | License record |
| --- | --- | --- |
| Panda MJCF and meshes | `assets/mujoco/franka_emika_panda/README.md` describes derivation from Franka robot descriptions | `assets/mujoco/franka_emika_panda/LICENSE` (Apache-2.0) |
| Flexiv Rizon 4S + Grav (downloaded externally) | `assets/robots/flexiv_sources.json`: MuJoCo Menagerie `370c43965323c0944b433b202aac5058b5f907a9` and official `flexivrobotics/flexiv_description` `2fc4f62329fa95e0280b7a1e45c4392397b401fb` | Apache-2.0; downloaded `arm/flexiv_rizon4s/LICENSE` and `grav/LICENSE` remain beside the external models |
| Allegro assets | `assets/mujoco/wonik_allegro/README.md` | `assets/mujoco/wonik_allegro/LICENSE` (SimLab BSD-style redistribution terms) |
| RoboTwin/ACT | `policy/ACT/third_party/robotwin/UPSTREAM.md` | RoboTwin MIT, nested ACT MIT, nested DETR Apache-2.0 licenses are retained |
| Diffusion Policy import | `policy/DP/UPSTREAM.md` and `upstream_manifest.json`; content-verified RoboTwin baseline `7a98861914e940e6802bbcd16cefdb578c396065`, with local adaptations listed | `policy/DP/LICENSE`; nested library licenses remain in `diffusion_policy/` |
| Reactive Diffusion Policy subset | `policy/RDP/rdp_training/SOURCE.md` records upstream revision `824c5e8` and local changes | `policy/RDP/rdp_training/LICENSE` contains several component notices, including model-specific terms; it is not a single blanket MIT grant |
| ViTacFormer and DETR | `policy/ViTacFormer/third_party/UPSTREAM.md` records revision `9f3bfa9a7274edc9b56b275e01e70d192f6dc03b` | Apache-2.0 license files retained in the upstream and DETR directories |
| OpenPI | `policy/pi05/third_party/openpi/VENDORED.md`, revision `15a9616a00943ada6c20a0f158e3adb39df2ccac` | `LICENSE` (Apache-2.0) and `LICENSE_GEMMA.txt` retained |
| IndustReal peg and hole meshes | `assets/mujoco/industreal/UPSTREAM.md`; three exact blobs from IsaacGymEnvs `aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3` | Adjacent `LICENSE.isaacgymenvs.txt` (NVIDIA BSD-3-Clause) and `factory-acknowledgments.txt` |
| Factory gear assembly | `assets/mujoco/finest_assets/factory_gear_assembly_v1/SOURCE.md`; historical Isaac conversion declaration, local source hashes, and comparison limits | Adjacent `LICENSE.factory.txt` (NVIDIA BSD-3-Clause) and `factory-acknowledgments.txt`, including NIST attribution |
| Table scene textures | `assets/mujoco/table_arena/UPSTREAM.md` and `source_manifest.json`; 16 exact robosuite blobs, including 13 random textures | Adjacent `LICENSE.robosuite.txt` retains upstream MIT and included MuJoCo notice |

Upstream documentation may describe robotics systems or model inputs not supported by this release. In particular, FINEST's ViTacFormer adapter uses a wrist force/torque proxy rather than upstream tactile-image sensors, and the vendored upstream hardware documentation is not a supported FINEST hardware workflow. External model weights and datasets are not bundled or relicensed by this code release.

## Recorded provenance limits

The audit resolved previously absent asset notices and narrowed the random texture pool. The remaining limits are recorded explicitly:

- Factory gear conversion: historical documents name Isaac Factory GearMesh and the transfer input; current OBJ geometry is unchanged from the recorded converted source. Official Factory license and NIST acknowledgment are retained. The original USD release and conversion script were not preserved, so byte-reproducible conversion and an exact match to upstream USDs are not claimed.
- Seven random textures with no verified original source were removed from the release. Their names and hashes are retained only as an archive ledger in the table texture source manifest. The release has 13 material choices rather than 20.
- DP: the recovered fixed upstream baseline and complete blob inventory do not prove the date or commit of the originally supplied ZIP. Current local changes are documented separately from that historical comparison.

Keep these component records, license texts, and acknowledgments with redistributed source. Historical archive tags preserve prior development snapshots, including excluded assets and external-artifact pointers; those snapshots do not define FINEST's supported release contents.
