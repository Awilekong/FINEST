# USB / Type-C 三档噪声 RL Expert 数据分布分析

## 1. 范围与结论

本报告检查 USB-A 与 Type-C 各三档观测噪声实验的 best checkpoint，
每个 checkpoint 采集 100 个成功 episode。采集使用 deterministic expert、
`seed_start=200000`、最多 500 step，并在首次成功后继续保留 30 个稳定成功 step。

结论：六组数据没有出现全局性的状态或动作分布塌缩，可以作为第一轮
ViTacFormer 行为克隆实验的数据。但是存在三类结构性偏窄：

1. 只保存成功轨迹会过滤最困难的噪声样本；Type-C 高噪声组最明显。
2. 每条轨迹约 16%--25% 是首次成功后的稳定保持段，容易放大终态动作占比。
3. 采集来自单个 deterministic checkpoint，且没有视觉或动力学随机化；同仿真域训练可用，
   但不能据此认为已经覆盖跨外观、跨动力学或多策略行为。

## 2. Checkpoint 与采集结果

| 资产 | 噪声（socket episode / yaw episode） | Best checkpoint | 256-episode strict eval | 采集成功/失败 | 采集成功率 | transitions |
|---|---:|---:|---:|---:|---:|---:|
| USB-A | 0 mm / 0 deg | `model_915.pt` | 241/256 = 94.14% | 100/8 | 92.59% | 13,711 |
| USB-A | 0.5 mm / 2 deg | `model_837.pt` | 236/256 = 92.19% | 100/11 | 90.09% | 16,622 |
| USB-A | 1 mm / 2 deg | `model_915.pt` | 221/256 = 86.33% | 100/16 | 86.21% | 19,341 |
| Type-C | 0 mm / 0 deg | `model_775.pt` | 252/256 = 98.44% | 100/5 | 95.24% | 12,388 |
| Type-C | 0.5 mm / 2 deg | `model_837.pt` | 245/256 = 95.70% | 100/11 | 90.09% | 13,147 |
| Type-C | 1 mm / 2 deg | `model_899.pt` | 212/256 = 82.81% | 100/31 | 76.34% | 14,701 |

注意：best eval 与数据采集使用不同 seed 集合，采集还要求连续 30 step 稳定成功，
所以两列成功率不要求完全相等。

总计为 600 个成功 episode、82 个失败 attempt、89,910 个成功轨迹 transition，
约 644.2 MiB。失败 attempt 保存在各数据集的 `failure/` 下，没有混入成功 BC 数据。

## 3. 完整性检查

六组均通过以下检查：

- `collection_summary.json` 均为 `complete: true`，每组恰好 100 个成功 episode。
- manifest 的 attempt 数量与成功/失败目录一致，attempt index 无重复。
- 每个成功 episode 的 Zarr 必需字段存在，所有字段第一维与 episode step 数一致。
- `demonstration_action` 为 7D，`rl_actor_obs_raw/normalized` 为 27D。
- 每条成功轨迹的 front 与 wrist 视频存在且非空。
- `dataset_meta.json` 中的 expert checkpoint 指向本表 best checkpoint；六个 checkpoint 的
  实际 SHA-256 均与数据元信息记录一致。

## 4. 轨迹与维度覆盖

| 资产/噪声 | episode 长度 median/p95 | 首次成功 median | EEF 路径 median/p95 | force p95/max | reset/noise PCA rank | 有效 action PCA rank | actor obs PCA rank | 成功后 transition |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| USB 0 | 124/230 | 94 | 55.5/70.4 mm | 7.6/11.7 N | 3.94/4 | 3.95/4 | 17.06/27 | 21.9% |
| USB 0.5 mm + 2 deg | 141/333 | 110 | 58.2/86.7 mm | 8.5/11.7 N | 7.79/8 | 3.81/4 | 16.69/27 | 18.2% |
| USB 1 mm + 2 deg | 158/379 | 126 | 61.5/96.9 mm | 10.1/14.7 N | 7.78/8 | 3.81/4 | 16.71/27 | 16.0% |
| Type-C 0 | 104/238 | 74 | 44.4/61.3 mm | 7.9/14.2 N | 3.95/4 | 3.89/4 | 17.04/27 | 24.2% |
| Type-C 0.5 mm + 2 deg | 115/248 | 85 | 45.4/61.7 mm | 10.2/29.1 N | 7.72/8 | 3.90/4 | 16.76/27 | 25.2% |
| Type-C 1 mm + 2 deg | 127/270 | 97 | 46.0/66.7 mm | 10.4/14.3 N | 7.68/8 | 3.81/4 | 16.82/27 | 20.5% |

### 4.1 没有全局塌缩的依据

- 六组 socket XY 的 5x5 网格均为 25/25，EEF-relative XY 为 23--24/25，
  true yaw 为 12/12，table height 覆盖配置范围的 97.7%--97.9%。
- 无观测噪声组的联合有效维数约为 3.94/4；加入 position/yaw episode noise 后为
  7.68--7.79/8。最近邻距离与同维随机参考之比为 0.983--1.045，未出现样本聚成少数点。
- EMA-applied 的四个有效动作 `x/y/z/yaw`，PCA effective rank 为 3.81--3.95/4，
  六组都需要全部 4 个主成分才能解释 90% 方差。
- 27D actor observation 的 effective rank 为 16.69--17.06；这是相关状态量导致的降维，
  不是只剩一两个模式。
- 100 张初始图像的 front effective rank 为 22.05--22.94，wrist 为 12.19--13.56。
  相机画面会随 reset 改变，但背景、材质、光照仍固定。

### 4.2 三档噪声是否产生了不同探索量

USB 的区分是清楚且单调的：从 0 到 0.5 mm，再到 1 mm，episode median
从 124 增到 141、158 step，首次成功从 94 增到 110、126 step，EEF 路径从
55.5 增到 58.2、61.5 mm，同时采集成功率从 92.59% 降至 90.09%、86.21%。
这三组能够表达“直接插入、少量纠偏、更多纠偏”三个等级。

Type-C 也呈单调趋势，但成功轨迹中的差距更小：episode median 为 104、115、127 step，
EEF 路径为 44.4、45.4、46.0 mm。高噪声主要体现为失败率从 4.76% 增到 23.66%，
而不是成功数据里出现同比例的长时间摸索。原因是成功轨迹筛选过滤了最难样本。

## 5. 成功筛选造成的偏差

USB 高噪声组中，成功样本 position-noise norm 均值为 1.58 mm，失败样本为
2.08 mm，KS `p=0.094`；差异存在趋势，但在 16 个失败样本下证据较弱。

Type-C 高噪声组偏差明确：

- position-noise norm：成功 1.51 mm，失败 2.05 mm，KS `p=0.00026`；
- absolute yaw noise：成功 1.36 deg，失败 2.08 deg，KS `p=0.0186`；
- `position-noise norm >= 1 mm` 的占比：成功 76.0%，失败 90.3%。

因此 Type-C 高噪声数据不是配置高斯分布的无偏样本，而是“该 expert 能成功处理的高噪声子集”。
如果目标只是标准行为克隆，这是合理的 expert 数据；如果目标是让 IL 学到高噪声尾部的恢复行为，
当前 100 条仍偏窄。

USB 低噪声组还出现 true-yaw 难例筛选：成功样本 `|true yaw|` 均值 21.25 deg，
失败为 30.71 deg，KS `p=0.021`。这不是 yaw observation noise 本身造成的，
而是较大真实初始旋转更难。

## 6. 对 ViTacFormer 数据处理的建议

第一轮训练可以直接使用这六组数据，不需要因“整体分布塌缩”而重采。转换时建议：

1. 用 episode 作为 train/validation 切分单位，禁止按 frame 随机切分，避免同一轨迹泄漏。
2. 训练目标只对有效动作 `x/y/z/yaw` 计算 loss；7D 契约中的 roll/pitch 是 unused，
   gripper width 在 insert-only 阶段固定。若模型接口必须保持 7D，则将三项固定并 mask loss。
3. 根据 `first_success_step` 截断或降权成功后的 30-step 尾段。建议先保留 5--10 step
   用于学习稳定保持，而不是让 16%--25% 的样本都来自终态。
4. 三档数据分别训练和评测，不先混合，以保留“中噪声数据可能最适合 IL”的实验假设。
5. Type-C 高噪声若进入正式数据规模，建议扩到至少 300 条成功轨迹，并按
   position-noise norm、absolute yaw noise 和初始 XY/yaw 分箱设成功配额；否则增加条数
   仍可能只重复容易成功的区域。
6. 当前视觉和动力学随机化关闭。若只在相同 MJLab 仿真域评测可以保持；若目标包含
   sim-to-real 或不同渲染条件，需要另外增加视觉/动力学域随机化数据，不能靠现有三档位姿噪声替代。

## 7. 数据位置

- USB 无噪声：`data/connector_insert/mjlab/usb_a_v3_no_observation_noise_staged_split_gate_physicsdiag_30m`
- USB 低噪声：`data/connector_insert/mjlab/usb_a_v3_epnoise_0p5mm_yaw2deg_staged_split_gate_physicsdiag_30m`
- USB 高噪声：`data/connector_insert/mjlab/usb_a_v3_epnoise_1mm_yaw2deg_staged_split_gate_physicsdiag_30m`
- Type-C 无噪声：`data/connector_insert/mjlab/type_c_v3_handle7p8_arc4_no_observation_noise_staged_typec_qacc_physicsdiag_30m`
- Type-C 低噪声：`data/connector_insert/mjlab/type_c_v3_handle7p8_arc4_epnoise_0p5mm_yaw2deg_staged_typec_qacc_physicsdiag_resume10m_to30m`
- Type-C 高噪声：`data/connector_insert/mjlab/type_c_v3_handle7p8_arc4_epnoise_1mm_yaw2deg_staged_typec_qacc_physicsdiag_30m`

每个数据目录包含 `distribution_report.md`、`distribution_summary.json`、
`initial_distribution.png`、`trajectory_distribution.png` 与 `initial_frame_montage.png`。
