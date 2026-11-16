# Release scope and support matrix

The first FINEST release consolidates the maintained insertion platform. A supported integration means the task/profile and adapter boundaries are part of the engineering target. It does not imply that trained checkpoints or measured success rates exist for every combination. Consult [validation](validation.md) for actual evidence.

## Tasks and backends

| Task ID | Contents | CPU/SB3 target | GPU/MJLab target |
| --- | --- | --- | --- |
| `regular_insert` | Circle and regular polygon insertion | Included | Included |
| `connector_insert` | USB-A and Type-C insertion | Included | Included |
| `charger_insert` | Charger/socket insertion | Included | Included |
| `gear_insert` | Gear insertion | Included | Included |
| `gear_assembly` | Medium gear placement and meshing | Included | Included |

The seven 0.5 mm regular/connector assets (circle, square, triangle, pentagon, octagon, USB-A, Type-C) use V3 in maintained profiles. Other clearances without a V3 replacement retain their existing version. V3 asset versions do not rename specialized charger/gear assets to an artificial V3. Task IDs and supported backends are owned by `envs/tasks/catalog.py`.

`insert_only` is the formal release mode. `grasp_then_insert` is experimental and requires an explicit task profile; its startup, grasp, and handoff behavior is not evidence of trained-policy performance.

## Policy coverage

| Adapter | Engineering target | Important boundary |
| --- | --- | --- |
| ACT | All five tasks | Task-matched observation/action and checkpoint contracts |
| DP | All five tasks | Model-specific conversion and diffusion execution |
| RDP | All five tasks | Reactive execution remains owned by the policy service |
| ViTacFormer | All five tasks | Visual-only release configuration; no tactile-performance claim |
| π0.5 | All five tasks | Optional model dependencies and externally supplied base weights |

The five policy families share collection and evaluation. They are not one merged Python dependency environment. Learned-policy quality and availability of compatible checkpoints are separate from adapter coverage.

## Explicit exclusions

Wall pivoting, snap-fit, surface processing, virtual guidance, universal control, interpretability experiments, xArm/Flexiv deployment, and hardware/teleoperation designs remain in historical archives. FTP is not a release baseline. Fine-grained failure attribution and contact-mask AA/MA metrics are not part of the released evaluation contract.

This release does not require publication of datasets, trained weights, paper figures, or performance tables. It does require coherent source interfaces, clean-install instructions, validation evidence, and traceable third-party assets. Old development configurations and artifacts are not accepted through compatibility aliases.
