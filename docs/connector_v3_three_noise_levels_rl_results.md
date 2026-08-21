# USB-A / Type-C V3 三档观测噪声 RL 实验结果

更新时间：2026-08-09。

本文记录用于后续 RL expert 数据采集的 USB-A 和 Type-C 三档观测噪声实验、最佳 checkpoint、正式评测结果及最佳模型视频。六组训练均已完成。

## 1. 实验口径

- 后端：MJLab GPU。
- 训练环境数：256，训练 seed：0。
- 目标步数：30M；实际最后 checkpoint 为 30,015,488 steps。
- 每约 1M steps 保存 checkpoint，并进行一次周期评测和视频录制。
- 正式模型选择：使用 `best_gpu_eval.json` 中 seed 100000 的 256-episode 严格成功率，不使用 5-episode 视频成功率选择模型。
- 视频：最佳 checkpoint 的 5 个连续 episode，front 和 wrist 两个视角，640×640、50 FPS。
- reset：synchronized。
- socket position 和 relative yaw 均使用每个 episode 固定的高斯偏差；六组均没有 step noise。
- 资产 clearance：USB-A 和 Type-C 均为 0.5 mm。

三档噪声定义如下：

| 等级 | Socket position episode noise（XYZ，各轴 σ） | Relative yaw episode noise（σ） | Step noise |
|---|---:|---:|---:|
| 无噪声 | 0 mm | 0° | 0 |
| 较低噪声 | 0.5 mm | 2° | 0 |
| 较高噪声 | 1.0 mm | 2° | 0 |

USB-A 三组使用同一 V3 资产和 `connector_insert_staged_split_gate` reward。Type-C 三组使用同一 V3 资产、7.8 mm handle、4 段圆弧 collision，以及同一套 Type-C 专属 staged reward：fine XY、分阶段插入比例、连续 alignment gate 和 qacc safety。Type-C 的 XYZ action threshold 为 `[10, 10, 7] mm`。

## 2. USB-A 结果

资产：`usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v3`。

| 噪声等级 | 最佳 checkpoint | Steps | 严格成功率 | 有效严格成功率 | Invalid | Mean return | 最佳视频 5-episode |
|---|---|---:|---:|---:|---:|---:|---:|
| 无噪声 | `model_915.pt` | 30,015,488 | 241/256 = 94.14% | 94.14% | 3/256 = 1.17% | 1843.58 | 5/5 = 100% |
| 0.5 mm / 2° | `model_837.pt` | 27,459,584 | 236/256 = 92.19% | 92.19% | 5/256 = 1.95% | 1627.36 | 5/5 = 100% |
| 1.0 mm / 2° | `model_915.pt` | 30,015,488 | 221/256 = 86.33% | 86.33% | 9/256 = 3.52% | 1421.53 | 5/5 = 100% |

### 2.1 无噪声

- 配置：[train.yaml](../config/connector_insert/mjlab/usb_a_v3_no_observation_noise_staged_split_gate_physicsdiag_30m/train.yaml)、[environment.yaml](../config/connector_insert/mjlab/usb_a_v3_no_observation_noise_staged_split_gate_physicsdiag_30m/environment.yaml)
- Run：[20260809_025724](../logs/rl/mjlab/connector_insert/usb_a_v3_no_observation_noise_staged_split_gate_physicsdiag_30m/20260809_025724)
- 最佳 checkpoint：[model_915.pt](../logs/rl/mjlab/connector_insert/usb_a_v3_no_observation_noise_staged_split_gate_physicsdiag_30m/20260809_025724/checkpoints/model_915.pt)
- 正式评测：[best_gpu_eval.json](../logs/rl/mjlab/connector_insert/usb_a_v3_no_observation_noise_staged_split_gate_physicsdiag_30m/20260809_025724/best_gpu_eval.json)
- 最佳视频：[front](../logs/rl/mjlab/connector_insert/usb_a_v3_no_observation_noise_staged_split_gate_physicsdiag_30m/20260809_025724/gpu_videos/best_checkpoint/trained_front.mp4)、[wrist](../logs/rl/mjlab/connector_insert/usb_a_v3_no_observation_noise_staged_split_gate_physicsdiag_30m/20260809_025724/gpu_videos/best_checkpoint/trained_wrist.mp4)、[summary](../logs/rl/mjlab/connector_insert/usb_a_v3_no_observation_noise_staged_split_gate_physicsdiag_30m/20260809_025724/gpu_videos/best_checkpoint/summary.json)
- 最佳正式评测失败分解：invalid physics 3、未插到底 9、XY 未对准 3。

### 2.2 较低噪声：0.5 mm / 2°

- 配置：[train.yaml](../config/connector_insert/mjlab/usb_a_v3_epnoise_0p5mm_yaw2deg_staged_split_gate_physicsdiag_30m/train.yaml)、[environment.yaml](../config/connector_insert/mjlab/usb_a_v3_epnoise_0p5mm_yaw2deg_staged_split_gate_physicsdiag_30m/environment.yaml)
- Run：[20260806_170320](../logs/rl/mjlab/connector_insert/usb_a_v3_epnoise_0p5mm_yaw2deg_staged_split_gate_physicsdiag_30m/20260806_170320)
- 最佳 checkpoint：[model_837.pt](../logs/rl/mjlab/connector_insert/usb_a_v3_epnoise_0p5mm_yaw2deg_staged_split_gate_physicsdiag_30m/20260806_170320/checkpoints/model_837.pt)
- 正式评测：[best_gpu_eval.json](../logs/rl/mjlab/connector_insert/usb_a_v3_epnoise_0p5mm_yaw2deg_staged_split_gate_physicsdiag_30m/20260806_170320/best_gpu_eval.json)
- 最佳视频：[front](../logs/rl/mjlab/connector_insert/usb_a_v3_epnoise_0p5mm_yaw2deg_staged_split_gate_physicsdiag_30m/20260806_170320/gpu_videos/best_checkpoint/trained_front.mp4)、[wrist](../logs/rl/mjlab/connector_insert/usb_a_v3_epnoise_0p5mm_yaw2deg_staged_split_gate_physicsdiag_30m/20260806_170320/gpu_videos/best_checkpoint/trained_wrist.mp4)、[summary](../logs/rl/mjlab/connector_insert/usb_a_v3_epnoise_0p5mm_yaw2deg_staged_split_gate_physicsdiag_30m/20260806_170320/gpu_videos/best_checkpoint/summary.json)
- 最佳正式评测失败分解：invalid physics 5、未插到底 8、XY 未对准 7。

### 2.3 较高噪声：1.0 mm / 2°

- 配置：[train.yaml](../config/connector_insert/mjlab/usb_a_v3_epnoise_1mm_yaw2deg_staged_split_gate_physicsdiag_30m/train.yaml)、[environment.yaml](../config/connector_insert/mjlab/usb_a_v3_epnoise_1mm_yaw2deg_staged_split_gate_physicsdiag_30m/environment.yaml)
- Run：[20260808_133936](../logs/rl/mjlab/connector_insert/usb_a_v3_epnoise_1mm_yaw2deg_staged_split_gate_physicsdiag_30m/20260808_133936)
- 最佳 checkpoint：[model_915.pt](../logs/rl/mjlab/connector_insert/usb_a_v3_epnoise_1mm_yaw2deg_staged_split_gate_physicsdiag_30m/20260808_133936/checkpoints/model_915.pt)
- 正式评测：[best_gpu_eval.json](../logs/rl/mjlab/connector_insert/usb_a_v3_epnoise_1mm_yaw2deg_staged_split_gate_physicsdiag_30m/20260808_133936/best_gpu_eval.json)
- 最佳视频：[front](../logs/rl/mjlab/connector_insert/usb_a_v3_epnoise_1mm_yaw2deg_staged_split_gate_physicsdiag_30m/20260808_133936/gpu_videos/best_checkpoint/trained_front.mp4)、[wrist](../logs/rl/mjlab/connector_insert/usb_a_v3_epnoise_1mm_yaw2deg_staged_split_gate_physicsdiag_30m/20260808_133936/gpu_videos/best_checkpoint/trained_wrist.mp4)、[summary](../logs/rl/mjlab/connector_insert/usb_a_v3_epnoise_1mm_yaw2deg_staged_split_gate_physicsdiag_30m/20260808_133936/gpu_videos/best_checkpoint/summary.json)
- 最佳正式评测失败分解：invalid physics 9、未插到底 9、XY 未对准 16、其他失败 1。

## 3. Type-C 结果

资产：`type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v3`。

| 噪声等级 | 最佳 checkpoint | Steps | 严格成功率 | 有效严格成功率 | Invalid | Mean return | 最佳视频 5-episode |
|---|---|---:|---:|---:|---:|---:|---:|
| 无噪声 | `model_775.pt` | 25,427,968 | 252/256 = 98.44% | 98.44% | 1/256 = 0.39% | 1722.59 | 5/5 = 100% |
| 0.5 mm / 2° | `model_837.pt` | 27,459,584 | 245/256 = 95.70% | 244/256 = 95.31% | 3/256 = 1.17% | 1602.37 | 5/5 = 100% |
| 1.0 mm / 2° | `model_899.pt` | 29,491,200 | 212/256 = 82.81% | 211/256 = 82.42% | 4/256 = 1.56% | 1277.77 | 3/5 = 60% |

“有效严格成功率”会排除同一 episode 中出现 invalid physics 的成功。Type-C 较低噪声有 1 个 episode 在先前成功后发生 invalid；较高噪声有 1 个成功与 invalid qacc 同步发生，因此这两组的有效严格成功率各比严格成功率少 1/256。

### 3.1 无噪声

- 配置：[train.yaml](../config/connector_insert/mjlab/type_c_v3_handle7p8_arc4_no_observation_noise_staged_typec_qacc_physicsdiag_30m/train.yaml)、[environment.yaml](../config/connector_insert/mjlab/type_c_v3_handle7p8_arc4_no_observation_noise_staged_typec_qacc_physicsdiag_30m/environment.yaml)
- Run：[20260808_160150](../logs/rl/mjlab/connector_insert/type_c_v3_handle7p8_arc4_no_observation_noise_staged_typec_qacc_physicsdiag_30m/20260808_160150)
- 最佳 checkpoint：[model_775.pt](../logs/rl/mjlab/connector_insert/type_c_v3_handle7p8_arc4_no_observation_noise_staged_typec_qacc_physicsdiag_30m/20260808_160150/checkpoints/model_775.pt)
- 正式评测：[best_gpu_eval.json](../logs/rl/mjlab/connector_insert/type_c_v3_handle7p8_arc4_no_observation_noise_staged_typec_qacc_physicsdiag_30m/20260808_160150/best_gpu_eval.json)
- 最佳视频：[front](../logs/rl/mjlab/connector_insert/type_c_v3_handle7p8_arc4_no_observation_noise_staged_typec_qacc_physicsdiag_30m/20260808_160150/gpu_videos/best_checkpoint/trained_front.mp4)、[wrist](../logs/rl/mjlab/connector_insert/type_c_v3_handle7p8_arc4_no_observation_noise_staged_typec_qacc_physicsdiag_30m/20260808_160150/gpu_videos/best_checkpoint/trained_wrist.mp4)、[summary](../logs/rl/mjlab/connector_insert/type_c_v3_handle7p8_arc4_no_observation_noise_staged_typec_qacc_physicsdiag_30m/20260808_160150/gpu_videos/best_checkpoint/summary.json)
- 最佳正式评测失败分解：invalid physics 1、未插到底 2、XY 未对准 1。

### 3.2 较低噪声：0.5 mm / 2°

该实验先训练 10M，再从 `model_305.pt` 续训至 30M。下表和视频使用完整 0–30M 范围内的最佳结果；10M 前最佳仅为 88.67%，低于续训阶段的 95.70%。

- 初始 10M 配置：[train.yaml](../config/connector_insert/mjlab/type_c_v3_handle7p8_arc4_epnoise_0p5mm_yaw2deg_staged_typec_qacc_physicsdiag_10m/train.yaml)
- 续训配置：[train.yaml](../config/connector_insert/mjlab/type_c_v3_handle7p8_arc4_epnoise_0p5mm_yaw2deg_staged_typec_qacc_physicsdiag_resume10m_to30m/train.yaml)、[environment.yaml](../config/connector_insert/mjlab/type_c_v3_handle7p8_arc4_epnoise_0p5mm_yaw2deg_staged_typec_qacc_physicsdiag_resume10m_to30m/environment.yaml)
- 续训 Run：[20260807_161000](../logs/rl/mjlab/connector_insert/type_c_v3_handle7p8_arc4_epnoise_0p5mm_yaw2deg_staged_typec_qacc_physicsdiag_resume10m_to30m/20260807_161000)
- 最佳 checkpoint：[model_837.pt](../logs/rl/mjlab/connector_insert/type_c_v3_handle7p8_arc4_epnoise_0p5mm_yaw2deg_staged_typec_qacc_physicsdiag_resume10m_to30m/20260807_161000/checkpoints/model_837.pt)
- 正式评测：[best_gpu_eval.json](../logs/rl/mjlab/connector_insert/type_c_v3_handle7p8_arc4_epnoise_0p5mm_yaw2deg_staged_typec_qacc_physicsdiag_resume10m_to30m/20260807_161000/best_gpu_eval.json)
- 最佳视频：[front](../logs/rl/mjlab/connector_insert/type_c_v3_handle7p8_arc4_epnoise_0p5mm_yaw2deg_staged_typec_qacc_physicsdiag_resume10m_to30m/20260807_161000/gpu_videos/best_checkpoint/trained_front.mp4)、[wrist](../logs/rl/mjlab/connector_insert/type_c_v3_handle7p8_arc4_epnoise_0p5mm_yaw2deg_staged_typec_qacc_physicsdiag_resume10m_to30m/20260807_161000/gpu_videos/best_checkpoint/trained_wrist.mp4)、[summary](../logs/rl/mjlab/connector_insert/type_c_v3_handle7p8_arc4_epnoise_0p5mm_yaw2deg_staged_typec_qacc_physicsdiag_resume10m_to30m/20260807_161000/gpu_videos/best_checkpoint/summary.json)
- 最佳正式评测失败分解：invalid physics 相关 episode 3，其中 1 个发生在先前成功后；未插到底 5、XY 未对准 1、其他失败 3。

### 3.3 较高噪声：1.0 mm / 2°

- 配置：[train.yaml](../config/connector_insert/mjlab/type_c_v3_handle7p8_arc4_epnoise_1mm_yaw2deg_staged_typec_qacc_physicsdiag_30m/train.yaml)、[environment.yaml](../config/connector_insert/mjlab/type_c_v3_handle7p8_arc4_epnoise_1mm_yaw2deg_staged_typec_qacc_physicsdiag_30m/environment.yaml)
- Run：[20260808_034901](../logs/rl/mjlab/connector_insert/type_c_v3_handle7p8_arc4_epnoise_1mm_yaw2deg_staged_typec_qacc_physicsdiag_30m/20260808_034901)
- 最佳 checkpoint：[model_899.pt](../logs/rl/mjlab/connector_insert/type_c_v3_handle7p8_arc4_epnoise_1mm_yaw2deg_staged_typec_qacc_physicsdiag_30m/20260808_034901/checkpoints/model_899.pt)
- 正式评测：[best_gpu_eval.json](../logs/rl/mjlab/connector_insert/type_c_v3_handle7p8_arc4_epnoise_1mm_yaw2deg_staged_typec_qacc_physicsdiag_30m/20260808_034901/best_gpu_eval.json)
- 最佳视频：[front](../logs/rl/mjlab/connector_insert/type_c_v3_handle7p8_arc4_epnoise_1mm_yaw2deg_staged_typec_qacc_physicsdiag_30m/20260808_034901/gpu_videos/best_checkpoint/trained_front.mp4)、[wrist](../logs/rl/mjlab/connector_insert/type_c_v3_handle7p8_arc4_epnoise_1mm_yaw2deg_staged_typec_qacc_physicsdiag_30m/20260808_034901/gpu_videos/best_checkpoint/trained_wrist.mp4)、[summary](../logs/rl/mjlab/connector_insert/type_c_v3_handle7p8_arc4_epnoise_1mm_yaw2deg_staged_typec_qacc_physicsdiag_30m/20260808_034901/gpu_videos/best_checkpoint/summary.json)
- 最佳正式评测失败分解：invalid physics 相关 episode 4、未插到底 12、XY 未对准 23、其他失败 6。

## 4. 结果解读与 expert 使用建议

1. 两种资产均呈现清晰的噪声难度梯度：噪声增大后，严格成功率下降，XY 未对准和 invalid 总体增加。
2. 无噪声和较低噪声 checkpoint 都达到 92% 以上正式严格成功率，可直接作为对应等级的数据采集 expert。
3. 较高噪声仍保持 USB-A 86.33%、Type-C 82.81% 的正式严格成功率，适合采集更多对准和接触修正轨迹，但采集时应过滤 failed/invalid episode，并单独记录成功轨迹占比。
4. 5-episode 视频只用于定性观察动作和探索行为。尤其 Type-C 高噪声视频为 60%，不能用这个小样本替代 256-episode 的 82.81% 正式结果。
5. 当前结果均来自单个训练 seed。它们足够用于现阶段 expert 数据采集，但如果要对三档 IL 数据质量做统计结论，应保持采集 episode 数、采集 seed、成功过滤规则及评测 seed 一致。
