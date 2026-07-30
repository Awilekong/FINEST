# Vendored RDP training subset

Source repository: `https://github.com/xiaoxiaoxh/Reactive-Diffusion-Policy`

Source commit: `824c5e8`

The included files retain the upstream license in `LICENSE`. This subset contains
only the code needed to train and infer the InsertJoco single-arm AT and latent
diffusion models. The following upstream-only paths were intentionally
excluded:

- ROS and real-robot environments, runners, publishers, and servers;
- camera and tactile hardware drivers;
- teleoperation and recording services;
- Timm, R3M, LoRA, dual-arm, and inter-gripper training paths;
- upstream task configurations unrelated to InsertJoco.

Local adaptations remove imports for those excluded paths, provide 50 Hz
InsertJoco task configurations, use two 320x320 RGB observations without random
crop, and select validation checkpoints using an episode-level 90/10 split.

`common/ensemble.py` is copied from the same upstream commit. The ROS-free
`policy/RDP/reactive_runner.py` ports the inference state machine from
`reactive_diffusion_policy/env_runner/real_runner.py`: relative observation
preprocessing, latent packing, separate TCP/gripper buffers, fresh-wrench RNN
decoding, relative-to-absolute conversion, and latest-step selection are kept.
Only observation acquisition and the final robot-command boundary are replaced
with InsertJoco benchmark interfaces.
