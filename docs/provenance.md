# Consolidation and archive ledger

FINEST is the renamed insertion platform previously developed as InsertJoco. The following selection decisions define the initial FINEST release. A decision to integrate a capability is not a claim that every source branch was merged wholesale or every validation gate has passed.

## Source selection

Original heads are preserved as `archive/insertjoco/<original-branch>` tags. Tags preserve historical identity and may contain excluded development work. Full hashes below identify the audited source snapshots.

| Original branch | Original head | Release disposition |
| --- | --- | --- |
| `DP-lmy` | `29d0122097f21583f96b1a5c8a6902316e5a99b6` | DP integration reference; use current shared contracts. |
| `MYLlmy-patch-1` | `a116bff5400ca75b9aea099e5cbdab6fd481eb02` | Audit uploaded policy changes; incorporate only supported DP pipeline fixes. |
| `MYLlmy-patch-2` | `d4914ad624bf239fc0e7f2f805a011c18f213715` | Audit uploaded policy changes; incorporate only supported DP pipeline fixes. |
| `Pengwei` | `f1956cc03c0bc0266cd720dcb208a875207d1c06` | Historical GPU/runtime precursor; retain only relevant fixes not already superseded. |
| `codex/backup-asset-overview-20261020` | `b4cd7256d043b8f037bccec0f2b66886eba8da38` | Asset inspection reference; no paper-figure publication requirement. |
| `codex/backup-gpu-cleanup-20261020` | `2e0463e60da88c279709f800d815d0174e58cd83` | Select training-process cleanup fixes. |
| `codex/backup-paper-figures-20261020` | `b40cf6e5629ccbe3328c1d5b3f9e5534773ef3c2` | Archive paper-specific figures and interpretability tooling. |
| `codex/backup-rizon-handle-20261020` | `d08b67e7a14da2b60a0355131d2b284f0cf141cf` | Archive hardware designs. |
| `codex/backup-sim2real-20261020` | `753a4cd2472565ce26d7167036f324a4036a3141` | Archive real-robot and hardware integration. |
| `codex/backup-snap-fit-20261020` | `fc2a46b07962fcc731a8ff65504005c79a01186a` | Archive snap-fit task work. |
| `codex/backup-stash-docs-site-20261021` | `db06ebcf3b87bbe93862833c49bdc05301f292ef` | Reuse documentation structure; one bilingual Sphinx site, no independent website. |
| `codex/backup-stash-evaluation-v2-20261021` | `3a3c95a2c99c02ffbf871aaec5dc2e803ec84e91` | Archive fine-grained diagnostics and contact-mask metrics; release basic metrics only. |
| `codex/task2-forceful` | `4b7bfd498110ab5de612a1f2d552f3c65024e313` | Archive surface-processing task work. |
| `codex/virtual-guidance-wrench-poc` | `290fd78c76e08237bccc012dd8990aa508740794` | Archive guidance/control experiment. |
| `feature/gpu-simulation` | `dadb62fb1841afe1059b59233d54b133eddb9496` | GPU runtime and process cleanup reference; integrate applicable fixes. |
| `feature/grasp-then-insert-demo` | `e26167ba0f9cd2fb776d3bf8e97756017f37a4d3` | Keep supported grasp/handoff behavior as experimental. |
| `lmy-dev` | `fab0e8744cb8a9875803d1bab3267a37473a7113` | Select relevant DP/dataset pipeline fixes without replacing platform architecture. |
| `main` | `d9431550a9eb71416cb01de5cd022d578f0d1caf` | Integration base; retain the task/catalog and common pipeline architecture. |
| `rdp_zsx` | `76f32ea480859a2d11e515c0d5d25689b4fe0600` | RDP adapter/training reference; retain current common evaluation boundary. |
| `sim2real-yyd` | `24724e49f510c1f982842da8ef5f9abc32553645` | Archive real-robot deployment reference. |
| `wall-pivot-lym` | `648546e806638ddc9b9c04b8c34383aff17573ac` | Archive wall-pivot variants. |
| `wjz-pivoting` | `b1433352bb2b80d94c2b2e5557afa2be8a848854` | Archive pivoting/universal-control experiments. |
| `xwg` | `0789d25bba7481db25f7082bad1b3d99fc58e021` | Historical asset generation and validation reference; superseded geometry is archived. |
| `xwg-il` | `57c193c3afb196dd3fc1ab626c217f2195ea0e7d` | ViTacFormer integration reference; retain wrist-force proxy and Cartesian contracts. |
| `xwg-new` | `844f545692afa230c34b3c0053234e37c49f3703` | Primary source for maintained V3 asset and insertion-profile improvements. |
| `zsx-dev` | `cf5bd006bd5a42016b9938f8b8816541b7dd33d6` | π0.5 workflow and path-portability reference. |
| `zyw-dev` | `b2f4365ea8b8a74dedf764b99d54e66487b9a37e` | Earlier ACT integration reference; reconcile with current public contracts. |
| `zyw-policy` | `b4a91eaf7306c4a059c7b57756d93bf48bd940f7` | Select ACT and π0.5 improvements; FTP remains archived. |

## Final branch layout

The target steady state is `main` plus three read-only backup branches:

- `backup/pre-finest-main`: the original main snapshot.
- `backup/integrated-before-rename`: the integrated source before FINEST interface renaming.
- `backup/finest-first-release`: the accepted first release snapshot.

Temporary integration branches are removed after acceptance. The archive tags retain all original branch heads independently of the three backup branches. Do not use an artificial merge to imply that archived functionality is supported.

Before deleting any old local or remote branch, verify its archive tag and the complete external Git mirror/bundle. Verify the final branch count and tag identities against the remote after publishing. Historical Git LFS payloads are tracked separately from Git object completeness, as described below. This document specifies the process; it is not evidence that remote renaming, public visibility, or branch deletion has occurred.

## Historical Git LFS exception

The Git mirror passed integrity checking, the all-ref Git bundle was verified, and all 28 original branch-head archive tags were pushed during consolidation. One historical checkpoint is represented by a valid Git LFS pointer but has no recovered offline payload:

- Archived path: `configs/wall_pivot_mjlab/checkpoints/wall_pivot_dr_success_model_2200.pt`.
- Archive tag: `archive/insertjoco/wjz-pivoting`, commit `b1433352bb2b80d94c2b2e5557afa2be8a848854`.
- LFS object: `sha256:3fdaf7d489abc198e7b6d83c5529c4a448f59466b7cedd86d0dbccccc9d733b2`, 320,784,992 bytes.
- Pointer Git blob: `9b1142223fa061a0f069c6feb2bbadda3e1c1f21`; introduced by `ec3df9a1a5f3ff81b2cab87693691f4eb4b0d919`.

The archive tag and pointer are preserved, and the remote LFS store is not deleted. Searches of the available server locations found no copy. The offline archive therefore contains complete Git history, **not a complete LFS payload backup**. This checkpoint belongs to the archived wall-pivot work and is not required to run the FINEST insertion release.

[GitHub documents](https://docs.github.com/en/repositories/working-with-files/managing-large-files/removing-files-from-git-large-file-storage) that removing files or references does not itself remove stored LFS objects. Consolidating branch references can proceed while retaining the archive tags and remote LFS store; offline restoration of this checkpoint remains unavailable until its payload can be recovered. The migration manifest records this exception separately from Git bundle validation.

## Version and compatibility

The intended initial public version is FINEST 1.0; the candidate's `VERSION` file identifies its current version. The historical InsertJoco 0.1.0 label is not a performance baseline. The new namespace deliberately rejects old public schemas and paths; internal schema version numbers are not reset automatically by a brand rename.

The release support boundary is [defined separately](release_scope.md). The repository-root `THIRD_PARTY_NOTICES.md` records verified upstream baselines, retained notices, excluded textures, and the remaining historical conversion limits. The random tabletop material pool was narrowed from 20 choices to 13 verified choices; old visual sampling distributions are not claimed to be identical.
