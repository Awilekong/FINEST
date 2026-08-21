# Connector MJLab 2 mm Episode Noise 约25M截止实验总结

更新时间：2026-08-02

## 1. 实验范围与状态

USB-A 和 Type-C 使用现有 0.5 mm clearance 资产。Socket position观测噪声
为XYZ每轴2 mm episode bias、0 mm step noise；relative-yaw观测保持5°
episode bias。训练原计划30M，后按用户要求在约25M停止，不再续训。
USB-A日志停止于25,133,056 steps，Type-C停止于24,870,912 steps；
两者最后完整checkpoint均为 `model_744.pt`（24,412,160 steps）。

本次停止后的后处理范围仅为 rollout success 曲线；**未执行 model selection，
也未生成所谓最佳checkpoint视频**。训练时已经完成的5M/10M/15M/20M
评测和5-episode视频予以保留。

综合曲线：[connector_episode_noise_2mm_rollout_success.png](../logs/rl/mjlab/connector_insert/connector_episode_noise_2mm_rollout_success.png)。

| 资产 | 最后日志steps | 最后checkpoint | 单资产CSV | 单资产曲线 |
| --- | ---: | --- | --- | --- |
| USB-A | 25,133,056 | `model_744.pt` | [CSV](../logs/rl/mjlab/connector_insert/usb_a_episode_noise_2mm_30m/20260802_042118/rollout_success.csv) | [PNG](../logs/rl/mjlab/connector_insert/usb_a_episode_noise_2mm_30m/20260802_042118/rollout_success.png) |
| Type-C | 24,870,912 | `model_744.pt` | [CSV](../logs/rl/mjlab/connector_insert/type_c_episode_noise_2mm_30m/20260802_042118/rollout_success.csv) | [PNG](../logs/rl/mjlab/connector_insert/type_c_episode_noise_2mm_30m/20260802_042118/rollout_success.png) |

## 2. 训练中正式评测与视频

数值为 `strict success / loose success / invalid`，每次256 episodes。
视频为训练过程中独立生成的5个连续episode，提前结束不补帧。

| Steps | USB-A | Type-C |
| ---: | ---: | ---: |
| 5M | 0.00% / 0.00% / 0.00% | 0.00% / 0.00% / 0.00% |
| 10M | 0.00% / 0.00% / 0.00% | 0.00% / 0.00% / 0.00% |
| 15M | 0.00% / 0.00% / 0.00% | 0.00% / 0.00% / 0.39% |
| 20M | 0.00% / 0.00% / 0.00% | 0.00% / 0.00% / 0.39% |

训练中视频：

- USB-A：5M ([front](../logs/rl/mjlab/connector_insert/usb_a_episode_noise_2mm_30m/20260802_042118/gpu_videos/iteration_00156/trained_front.mp4), [wrist](../logs/rl/mjlab/connector_insert/usb_a_episode_noise_2mm_30m/20260802_042118/gpu_videos/iteration_00156/trained_wrist.mp4))；10M ([front](../logs/rl/mjlab/connector_insert/usb_a_episode_noise_2mm_30m/20260802_042118/gpu_videos/iteration_00311/trained_front.mp4), [wrist](../logs/rl/mjlab/connector_insert/usb_a_episode_noise_2mm_30m/20260802_042118/gpu_videos/iteration_00311/trained_wrist.mp4))；15M ([front](../logs/rl/mjlab/connector_insert/usb_a_episode_noise_2mm_30m/20260802_042118/gpu_videos/iteration_00466/trained_front.mp4), [wrist](../logs/rl/mjlab/connector_insert/usb_a_episode_noise_2mm_30m/20260802_042118/gpu_videos/iteration_00466/trained_wrist.mp4))；20M ([front](../logs/rl/mjlab/connector_insert/usb_a_episode_noise_2mm_30m/20260802_042118/gpu_videos/iteration_00621/trained_front.mp4), [wrist](../logs/rl/mjlab/connector_insert/usb_a_episode_noise_2mm_30m/20260802_042118/gpu_videos/iteration_00621/trained_wrist.mp4))
- Type-C：5M ([front](../logs/rl/mjlab/connector_insert/type_c_episode_noise_2mm_30m/20260802_042118/gpu_videos/iteration_00156/trained_front.mp4), [wrist](../logs/rl/mjlab/connector_insert/type_c_episode_noise_2mm_30m/20260802_042118/gpu_videos/iteration_00156/trained_wrist.mp4))；10M ([front](../logs/rl/mjlab/connector_insert/type_c_episode_noise_2mm_30m/20260802_042118/gpu_videos/iteration_00311/trained_front.mp4), [wrist](../logs/rl/mjlab/connector_insert/type_c_episode_noise_2mm_30m/20260802_042118/gpu_videos/iteration_00311/trained_wrist.mp4))；15M ([front](../logs/rl/mjlab/connector_insert/type_c_episode_noise_2mm_30m/20260802_042118/gpu_videos/iteration_00466/trained_front.mp4), [wrist](../logs/rl/mjlab/connector_insert/type_c_episode_noise_2mm_30m/20260802_042118/gpu_videos/iteration_00466/trained_wrist.mp4))；20M ([front](../logs/rl/mjlab/connector_insert/type_c_episode_noise_2mm_30m/20260802_042118/gpu_videos/iteration_00621/trained_front.mp4), [wrist](../logs/rl/mjlab/connector_insert/type_c_episode_noise_2mm_30m/20260802_042118/gpu_videos/iteration_00621/trained_wrist.mp4))

## 3. 训练期 invalid physics

| 资产 | qacc limit | Peg tilt | Grasp separation | Invalid合计 | EPA warnings |
| --- | ---: | ---: | ---: | ---: | ---: |
| USB-A | 2 | 0 | 0 | 2 | 0 |
| Type-C | 39 | 0 | 0 | 39 | 0 |
| 合计 | 41 | 0 | 0 | 41 | 0 |

## 4. Reward 与观测

两个资产使用 `factory_v1` / `tacinsert` connector reward：XY/Z distance、
action与action-gradient penalty、插入milestone、30 N wrist-force penalty，
以及基于symmetry phase error的orientation reward和phase gating。Actor使用
27维观测，包含相对socket position、phase sin/cos、wrench、速度与previous
action；Critic使用71维privileged state。MuJoCo EPA horizon为64。

## 5. 结论

USB-A和Type-C已按用户要求停在约25M。Rollout success曲线、训练中评测
和训练中视频均已核验；停止后未做model selection。
