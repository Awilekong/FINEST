# RoboTwin vendored policy code

- Source repository: https://github.com/RoboTwin-Platform/RoboTwin.git
- Source checkout: `/home/YongweiZhang/Github_Projects/RoboTwin`
- Source commit: `7a98861914e940e6802bbcd16cefdb578c396065`
- Vendored date: 2026-07-15
- Extracted scope: `policy/ACT` and the repository root `LICENSE`
- Extraction method: `git archive` from the recorded commit, independent of the source worktree state

## Local adaptations

The vendored code is adapted only where required by the InsertJoco
`single-arm-insert` contract:

- 13-dimensional ACT state and 6-dimensional environment action.
- Two RGB cameras in fixed `[front, wrist]` order.
- Strict pre-action alignment: `observation[t] -> action[t]`.
- Episode-level train/validation split.
- Normalization statistics fitted on unpadded training steps only.
- Training and inference interfaces that keep state and action dimensions separate.

InsertJoco conversion, training, inference, and evaluation entry points live
outside this vendored directory under `act/`.
