# Upstream

The Diffusion Policy implementation under `diffusion_policy/` was copied from
RoboTwin `policy/DP` in the user-provided `RoboTwin-main.zip`.

InsertJoco-specific code is kept in the outer `policy/DP/` wrapper files:
`conversion.py`, `robotwin_adapter.py`, `train.py`, `deploy_policy.py`, and the
shell/config entrypoints. The model, dataset, vision encoder, diffusion network,
and workspace implementation under `diffusion_policy/` remain upstream code.
