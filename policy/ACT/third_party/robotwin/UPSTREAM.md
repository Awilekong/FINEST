# RoboTwin vendored policy code

- Source repository: https://github.com/RoboTwin-Platform/RoboTwin.git
- Source checkout: `/home/YongweiZhang/Github_Projects/RoboTwin`
- Source commit: `7a98861914e940e6802bbcd16cefdb578c396065`
- Vendored date: 2026-07-15
- Extracted scope: `policy/ACT` and the repository root `LICENSE`
- Extraction method: `git archive` from the recorded commit, independent of the source worktree state

## Local adaptations

The files under `ACT/` are unmodified. InsertJoco-specific state/action
contracts, data conversion, training configuration, checkpoint handling and
policy serving live outside the vendored directory in
`policy/ACT/`.

Raw data collection and evaluation rollout are policy-independent benchmark
features and live in `benchmark/`.
