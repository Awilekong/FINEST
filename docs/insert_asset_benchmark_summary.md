# InsertJoco Insertion Asset Benchmark Summary

本文档记录当前 InsertJoco 插入资产 benchmark 的阶段性 baseline：常规多边形资产、USB-A / Type-C connector 资产、文件位置、生成方式、验证方式和当前设计边界。

## 当前结论

当前版本已经可以作为第一版 benchmark asset baseline 使用。

- 活动常规插入资产：35 个（5 种 shape × 7 档 clearance）
- Connector 插入资产：2 个
- 总计：37 个当前活动 baseline 资产
- 历史兼容资产：7 个 `triangle_inverted`，保留在磁盘上但不再进入默认 benchmark
- 额外视觉策略对照资产：6 个 `profile_ring` 样例，不作为当前训练 baseline
- 资产视觉策略：`base_plate_with_rectangular_fixture_visual`
- Socket 外形：统一 rectangular tray / fixture
- Hole 形状：随 shape 变化
- Collision 策略：保守稳定版，不加入 connector 内部 tongue 碰撞
- 最新历史全集 validation：44/44 pass，包含当前活动 37 个资产和 7 个 legacy 倒三角资产
- 最新仓库资产 validation：50/50 pass，包含上述 44 个资产 + 6 个 `profile_ring` 对照资产
- 最新 env smoke：
  - 历史全集 44：regular rect fixture 84/84 pass，connector plug 4/4 pass
  - 仓库资产 50：single/bimanual 合计 100/100 pass，包含 44 个 baseline + 6 个 `profile_ring` 对照资产
- RL 接入：`PandaSingleAssemblyRLEnv`、SB3 train/eval/matrix 脚本已支持 `asset_id`
- RL 质量配置：训练、smoke 和诊断脚本支持 `--held-peg-mass auto`
- 最新历史全集 SB3 smoke：44/44 pass，使用 `--held-peg-mass auto`
- 最新代表资产 reset/grasp 诊断：9/9 代表任务 zero-action invalid rate 为 0，使用 `--held-peg-mass auto`
- 100k per-asset RL pilot：8 个代表资产训练/eval/video 全流程跑通，但 final deterministic eval 暂无成功插入
- 插入动画 GIF：44/44 已生成

当前不建议继续直接修改 collision。USB-A / Type-C 的内部 tongue 和 contact pads 已经作为 visual-only 几何出现，但 collision 仍保持外轮廓插入任务，保证当前基线稳定可跑。Connector baseline 只保留 `0.5 mm` clearance，不再跟随 regular polygon 的 7 档 clearance ladder。

2026-07-08 RL 诊断结论：regular/circular 资产使用 `sim_scale=4.5` 后，沿用旧圆柱 tuned mass `0.064125 kg` 会让 zero-action 阶段出现 `peg_qacc` invalid。将这类资产的 held peg mass 调到 `0.35 kg` 后，1mm 代表资产的 reset/grasp 诊断稳定。Connector plug 使用 `0.10 kg`；旧值 `0.064125 kg` 在新 Type-C `0.5 mm` baseline 上出现过 1/20 zero-action `peg_qacc` invalid。

2026-07-08 100k RL pilot 结论：`circle/square/triangle/pentagon/octagon + usb_a/type_c` 共 8 个代表资产完成 100k PPO 短训和 final eval 视频保存，但 5-episode deterministic eval 中 8/8 资产成功率仍为 0。主要 invalid reason 是 `pinch_to_grasp`，少数资产还出现 `peg_qacc`。这说明资产接入、训练、评估和视频导出链路已经打通，但还不建议直接扩大到完整 clearance difficulty curve；下一步应先在 default round 或 circle/square 上跑更长 sanity train，并定位 `pinch_to_grasp` 的起点。

## 核心文件位置

正式规格文件：

```text
configs/assets/asset_spec.yaml
```

详细设计说明：

```text
docs/asset_spec_notes.md
docs/insert_asset_benchmark_summary.md
docs/single_arm_rl_clean_baseline_debug_log.md
docs/reports/rlscale1p5_old/README.md
```

生成脚本：

```text
scripts/generate_insert_assets.py
scripts/generate_insert_assets_rectangular_fixture.py
scripts/generate_insert_assets_profile_ring.py
scripts/make_insert_asset_overview.py
scripts/render_insert_asset_animation.py
```

验证和环境 smoke test：

```text
scripts/validate_insert_assets.py
scripts/smoke_insertjoco_asset_env.py
scripts/smoke_insertjoco_asset_batch.py
```

InsertJoco 环境接入代码：

```text
dexjoco/dexjoco/sim/envs/panda_bimanual_assembly_env.py
```

生成资产根目录：

```text
dexjoco/dexjoco/sim/envs/xmls/insertjoco_assets/
```

生成 preview scene：

```text
dexjoco/dexjoco/sim/envs/xmls/generated_insert_scenes/
```

环境自动生成 arena：

```text
dexjoco/dexjoco/sim/envs/xmls/generated_insert_arenas/
```

## RL 训练接入

当前 state-based single-arm RL 入口已经支持生成资产。核心变化：

- `scripts/train_single_arm_insert_sb3.py` 增加 `--asset-id`，训练参数会写入 `params.yaml`。
- `scripts/eval_single_arm_insert_sb3.py` 增加 `--asset-id`，可按 checkpoint 参数默认资产评估，也可显式覆盖资产。
- `scripts/eval_single_arm_insert_matrix.py` 增加 `--asset-id`，矩阵评估报告会记录实际使用资产。
- `scripts/train_single_arm_insert_best_c003.sh` 支持环境变量 `ASSET_ID=...`。
- `scripts/smoke_single_arm_insert_sb3_assets.py` 可批量对生成资产执行极小步数 SB3 训练 smoke test。
- `scripts/diagnose_single_arm_insert_grasp.py` 可批量诊断 reset/grasp 稳定性，输出夹持距离、peg 倾角、qacc、接触 penetration 和 invalid physics 原因。
- RL 环境会根据资产宽度自动推断 gripper pregrasp width；default round peg 仍保持原来的 pregrasp 设置。
- `step()` 的 `info` 中包含 `asset_id`、`rl_peg_grip_width`、`rl_pregrasp_width` 和 `rl_initial_hand_z`，便于排查不同资产 reset 是否合理。
- `--held-peg-mass auto` 规则：
  - default round：`0.064125 kg`
  - `sim_scale < 3.0` 的 RL-scale generated assets：`0.064125 kg`
  - legacy 4.5 scale circular / regular polygon：`0.35 kg`
  - legacy 4.5 scale connector plug：`0.10 kg`
  - 手动传入数字时优先使用手动值。

训练一个 square 1mm 资产的 smoke/短训示例：

```bash
MUJOCO_GL=egl conda run --no-capture-output -n insertjoco-rl-py311-cu121 python \
  scripts/train_single_arm_insert_sb3.py \
  --asset-id square_clearance_1mm_rect_fixture_rlscale1p5 \
  --held-peg-mass 0.064125 \
  --run-dir logs/single_arm_insert_sb3/square_clearance_1mm_rect_fixture_rlscale1p5_smoke \
  --total-timesteps 1024 \
  --num-envs 1 \
  --vec-env dummy \
  --device cpu
```

使用当前 best-c003 脚本训练指定资产：

```bash
ASSET_ID=square_clearance_1mm_rect_fixture_rlscale1p5 \
  HELD_PEG_MASS=0.064125 \
  bash scripts/train_single_arm_insert_best_c003.sh
```

`train_single_arm_insert_best_c003.sh` 默认使用稳定 RL baseline mass `0.064125 kg`；只有复查 legacy 4.5 scale 资产时才显式使用 `auto`。

评估 checkpoint：

```bash
MUJOCO_GL=egl conda run --no-capture-output -n insertjoco-rl-py311-cu121 python \
  scripts/eval_single_arm_insert_sb3.py \
  --run-dir logs/single_arm_insert_sb3/square_clearance_1mm_rect_fixture_rlscale1p5_smoke \
  --asset-id square_clearance_1mm_rect_fixture_rlscale1p5
```

当前已通过的 RL 回归测试：

```text
scripts/test_single_arm_insert_rl.py
scripts/test_single_arm_insert_sb3.py
scripts/smoke_single_arm_insert_sb3_assets.py --report-root /tmp/insertjoco_rlscale1p5_smoke
```

旧 4.5 scale 的 SB3 smoke、reset/grasp diagnostics 和 100k pilot 原始输出已于 2026-07-14 清理。当前 RL 只以 `*_rlscale1p5` 资产和正式 100k consolidated table 为准：

```text
docs/reports/rlscale1p5_old/archive_20260714/single_arm_insert_baseline_v1_20260712/formal_regular_connector_100k_table.md
docs/reports/rlscale1p5_old/archive_20260714/single_arm_insert_baseline_v1_20260712/formal_regular_connector_100k_table.csv
docs/reports/rlscale1p5_old/README.md
```

渲染预览图：

```text
docs/pics/generated_insert_assets/
```

验证报告：

```text
docs/reports/insert_asset_validation/
docs/reports/insert_asset_env_smoke/
```

## Conda 环境

推荐使用的 Conda 环境：

```text
insertjoco-rl-py311-cu121
```

当前 RL 环境是 Python 3.11，主要依赖：

```text
torch: 2.5.1 + CUDA 12.1
stable-baselines3: 2.9.0
sb3-contrib: 2.9.0
tensorboard: 2.21.0
matplotlib: 3.11.0
mujoco: 3.4.0
```

说明：`stable-baselines3==2.9.0` 的包元数据声明 `torch>=2.8`，但当前机器 driver 更适合 CUDA 12.1，因此本环境使用 `torch==2.5.1` 的 CUDA 12.1 构建。实际 InsertJoco RL、SB3 smoke test 和极小 CUDA 训练已经跑通；正式长训时仍建议先做短训对比 CPU / CUDA 吞吐。

推荐直接调用该环境内的 Python：

```bash
conda activate insertjoco-rl-py311-cu121
python ...
```

生成和 smoke 脚本内部会设置：

```text
MUJOCO_GL=egl
```

因此无头机器上通常不需要每次手动 export。若单独运行其他 MuJoCo 脚本，可以显式设置：

```bash
export MUJOCO_GL=egl
```

## 当前资产集合

### Regular Rect Fixture Assets

当前活动 regular baseline 包含 5 种 shape，每种 7 个 clearance，共 35 个资产。

Shapes：

```text
circle
square
triangle_upright
pentagon
octagon
```

`triangle_inverted` 与 `triangle_upright` 只相差平面内旋转；socket yaw 已在
环境中随机化，因此不再把它计为独立几何类别。旧资产仍保留，并可用
`--shape triangle_inverted` 显式生成以复现历史实验。

Clearance ladder：

```text
2.0 mm
1.0 mm
0.5 mm
0.1 mm
0.05 mm
0.02 mm
0.01 mm
```

命名模式：

```text
{shape}_clearance_{clearance_token}mm_rect_fixture
```

例子：

```text
square_clearance_1mm_rect_fixture
octagon_clearance_0p05mm_rect_fixture
triangle_upright_clearance_0p01mm_rect_fixture
```

### Connector Plug Assets

当前 connector baseline 包含 2 种 connector，每种 1 个 clearance，共 2 个资产。

Shapes：

```text
usb_a
type_c
```

命名模式：

```text
{shape}_clearance_{clearance_token}mm_rect_fixture_connector_plug
```

例子：

```text
usb_a_clearance_0p5mm_rect_fixture_connector_plug
type_c_clearance_0p5mm_rect_fixture_connector_plug
```

## 几何规格

### 全局比例

规格中的几何尺寸以 nominal millimeter 记录，导出到 MuJoCo 时使用：

```text
sim_scale = 4.5
```

例如 regular peg nominal profile size 为 `8.0 mm`，导出后外轮廓约为：

```text
8.0 mm * 4.5 = 36.0 mm = 0.036 m
```

保留 `4.5` 是为了和当前 Panda / table / grasp 尺度兼容。后续若要切换到真实 SI 尺寸，需要同时重调环境、相机、grasp pose 和 controller。

### Regular Peg

Regular 资产的 peg 参数：

```text
nominal_outer_profile_size_mm: 8.0
insertable_length_mm: 30.0
handle_length_mm: 20.0
handle_profile_scale: 1.0
local_insertion_axis: +z
```

`handle_profile_scale = 1.0` 表示 handle 使用与 nominal peg size 相同的尺度。大多数 regular peg 的上段和插入段横截面同形状；triangle 是例外：正式设计允许“插入段 profile + 独立 grasp handle”，因此 `triangle_upright` 和 `triangle_inverted` 的 insertable 仍是三角形，socket hole 仍是三角形，但 handle/collision handle 使用圆柱截面，以便真实夹爪力下稳定抓取。

### Connector Peg

Connector 资产是两段式短插头。Socket wall height 对 connector 做 shape-specific override，
与 insertable length 对齐，避免插到底时 rear body / handle 被整个埋入 socket：

| Shape | Insertable length | Rear body length | Total length | Socket wall height |
| --- | ---: | ---: | ---: | ---: |
| `usb_a` | `14.0 mm` | `6.0 mm` | `20.0 mm` | `12.0 mm` |
| `type_c` | `7.0 mm` | `5.0 mm` | `12.0 mm` | `6.2 mm` |

Connector profile：

| Shape | Profile | Nominal dimensions |
| --- | --- | ---: |
| `usb_a` | rounded rectangle | `12.0 x 4.5 mm`, corner radius `0.5 mm` |
| `type_c` | capsule / rounded rectangle | `8.4 x 2.6 mm`, corner radius `1.3 mm` |

Connector rear body：

| Shape | Rear body visual scale | Rear body collision scale |
| --- | ---: | ---: |
| `usb_a` | `1.20x` | `1.00x` |
| `type_c` | `1.25x` | `1.00x` |

后段视觉放大是为了更像真实短插头的外壳/握持段；后段 collision 暂时不放大，是为了保持当前 outer-profile 插入任务和 bottom-contact 成功判定稳定。

Connector visual details：

| Shape | Peg tongue | Socket tongue | Contact pads |
| --- | --- | --- | --- |
| `usb_a` | offset `+0.75 mm` | offset `-0.75 mm` | one-sided, 4 pads |
| `type_c` | centered | centered | two-sided, 8 pads per side |

这些 tongue/contact pads 当前都是 visual-only，不参与 MuJoCo collision。

## Socket 规格

当前 socket 外形策略：

```text
outer_style: rectangular_tray
visual_strategy: base_plate_with_rectangular_fixture_visual
```

Socket 基础尺寸：

```text
base_plate_size_mm: [40.0, 40.0]
fixture_visual_size_mm: [28.0, 28.0]
base_plate_thickness_mm: 3.0
wall_height_mm: 25.0
wall_thickness_mm: 8.0
bottom_contact_thickness_mm: 0.45
```

`wall_height_mm: 25.0` 是 regular polygon / circle 的默认深度。Connector assets
使用 shape-specific override：

```text
usb_a.socket_wall_height_mm: 12.0
type_c.socket_wall_height_mm: 6.2
```

因此 connector 插到底时，只有 insertable front shell 进入 socket，rear body / handle
会留在 socket 口外。

解释：

- `base_plate_size_mm` 是最底层 tray/base 尺寸。
- `fixture_visual_size_mm` 是中间 raised fixture 的视觉尺寸，故意比底座小，避免外观像整块大方砖。
- hole 的实际 shape 由 peg profile 和 clearance 决定。
- socket visual mesh 可以是带孔 mesh，因为它不参与碰撞。
- socket collision 使用 base + wall pieces + bottom contact，不依赖非凸 hole mesh。

## Clearance 定义

当前 clearance 是 peg 外轮廓和 socket inner boundary 之间的名义几何间隙。

对于 regular polygon：

```text
socket apothem = peg apothem + clearance / 2
```

对于 connector profile：

```text
socket width  = peg width  + clearance
socket height = peg height + clearance
corner radius = peg corner radius + clearance / 2
```

这里的 clearance 不是制造公差 `tolerance`。制造公差可以后续作为 dimension randomization 单独加入。

## 单个资产目录结构

Regular asset 示例：

```text
dexjoco/dexjoco/sim/envs/xmls/insertjoco_assets/square_clearance_1mm_rect_fixture/
├── square_clearance_1mm_rect_fixture.xml
├── metadata.yaml
└── meshes/
    ├── square_clearance_1mm_rect_fixture_peg_visual.stl
    ├── square_clearance_1mm_rect_fixture_peg_insertable.stl
    ├── square_clearance_1mm_rect_fixture_peg_handle.stl
    ├── square_clearance_1mm_rect_fixture_socket_visual.stl
    └── square_clearance_1mm_rect_fixture_socket_bottom_contact.stl
```

Connector asset 示例：

```text
dexjoco/dexjoco/sim/envs/xmls/insertjoco_assets/usb_a_clearance_0p5mm_rect_fixture_connector_plug/
├── usb_a_clearance_0p5mm_rect_fixture_connector_plug.xml
├── metadata.yaml
└── meshes/
    ├── usb_a_clearance_0p5mm_rect_fixture_connector_plug_peg_visual.stl
    ├── usb_a_clearance_0p5mm_rect_fixture_connector_plug_peg_insertable.stl
    ├── usb_a_clearance_0p5mm_rect_fixture_connector_plug_peg_handle.stl
    ├── usb_a_clearance_0p5mm_rect_fixture_connector_plug_peg_shell_visual.stl
    ├── usb_a_clearance_0p5mm_rect_fixture_connector_plug_peg_tongue_visual.stl
    ├── usb_a_clearance_0p5mm_rect_fixture_connector_plug_socket_visual.stl
    ├── usb_a_clearance_0p5mm_rect_fixture_connector_plug_socket_tongue_visual.stl
    └── usb_a_clearance_0p5mm_rect_fixture_connector_plug_socket_bottom_contact.stl
```

每个资产目录中的 `metadata.yaml` 是集成和验证的关键文件，包含：

- `asset_id`
- shape / family / clearance
- sim scale
- profile dimensions
- connector visual detail specs
- generated XML path
- preview scene path
- preview image paths
- mesh paths
- MuJoCo body / geom / site names

## Preview 图片

每个 regular asset 的 preview 目录：

```text
docs/pics/generated_insert_assets/{asset_id}/
```

当前仓库内已迁入 44 个 baseline asset 的静态预览和 GIF 动画：

```text
front.png
top.png
top_raw.png
profile.png
env_single_front.png
env_bimanual_ego.png
insertion_demo.gif
```

Connector asset 额外包含：

```text
tip.png
```

图片含义：

- `front.png`：MuJoCo preview scene 前视图，用于检查 MJCF、材质、视觉 mesh 是否加载。
- `top.png`：MuJoCo preview scene 俯视图。Connector 中看到的是 peg rear body 顶部，不是插入端面。
- `top_raw.png`：未做额外裁剪/排版的 MuJoCo top render，用于 audit。
- `profile.png`：几何绘制的 peg/socket 横截面示意，最适合检查 hole shape 和 clearance。
- `tip.png`：connector 插入端面的几何绘图，最适合检查 USB-A tongue 偏置、Type-C tongue 居中和金属 contact pads。
- `env_single_front.png`：InsertJoco single-arm environment render。
- `env_bimanual_ego.png`：InsertJoco bimanual environment render。
- `insertion_demo.gif`：peg-to-socket 插入过程的 kinematic animation。

`profile_ring` 对照样例的图片保存在：

```text
docs/pics/socket_visual_strategy_comparison/profile_ring/
```

Overview 图片：

```text
docs/pics/generated_insert_assets/rect_fixture_42_overview_front.png
docs/pics/generated_insert_assets/rect_fixture_42_overview_top.png
docs/pics/generated_insert_assets/rect_fixture_42_overview_profile.png
docs/pics/generated_insert_assets/connectors_connector_plug_2_overview_front.png
docs/pics/generated_insert_assets/connectors_connector_plug_2_overview_top.png
docs/pics/generated_insert_assets/connectors_connector_plug_2_overview_profile.png
docs/pics/generated_insert_assets/connectors_connector_plug_2_overview_tip.png
docs/pics/generated_insert_assets/connectors_connector_plug_2_overview_env_single_front.png
docs/pics/generated_insert_assets/connectors_connector_plug_2_overview_env_bimanual_ego.png
```

Insertion animation 示例输出。当前 44 个 baseline assets 均已迁入 `insertion_demo.gif`；MP4 和 contact sheet 只保留 square 1mm 示例：

```text
docs/pics/generated_insert_assets/square_clearance_1mm_rect_fixture/insertion_demo.mp4
docs/pics/generated_insert_assets/square_clearance_1mm_rect_fixture/insertion_demo.gif
docs/pics/generated_insert_assets/square_clearance_1mm_rect_fixture/insertion_demo_contact_sheet.png
```

所有 baseline assets 的 GIF-only 动画路径：

```text
docs/pics/generated_insert_assets/<asset_id>/insertion_demo.gif
```

## Collision 策略

当前 collision 是稳定 baseline，不追求真实 USB/Type-C 内部接触。

Regular assets：

- Peg insertable collision：circle 使用 cylinder，其余 profile 使用 convex mesh。
- Peg handle collision：默认与 peg 横截面一致；triangle 使用圆柱 handle collision。
- Socket collision：base box + wall pieces + bottom contact。
- Socket visual mesh 不参与 collision。

Connector assets：

- Peg insertable collision：solid outer-profile mesh。
- Peg rear body collision：`1.00x` outer-profile mesh，透明渲染。
- Peg shell / tongue / contact pads：visual-only。
- Socket tongue：visual-only。
- Socket collision：base box + wall pieces + bottom contact。

为什么暂时不做内部 tongue collision：

- MuJoCo mesh collision 默认按 convex hull 处理，一个 hollow connector mesh 会被填洞。
- 如果直接给 socket tongue 开 collision，而 peg 仍是 solid outer profile，会立刻卡死。
- 正确做法需要把 peg collision 拆成 shell wall pieces，再给 socket tongue 单独 convex collision。
- 这会影响最小 clearance 下的稳定性，应作为新版本 `connector_collision_v1` 单独实验，不应污染当前 baseline。

## 生成命令

生成 35 个 active regular rect fixture：

```bash
python \
  scripts/generate_insert_assets_rectangular_fixture.py \
  --shape all_regular \
  --all-clearances \
  --asset-id-suffix rect_fixture
```

生成 2 个 connector plug：

```bash
python \
  scripts/generate_insert_assets_rectangular_fixture.py \
  --shape all_connectors \
  --all-clearances \
  --asset-id-suffix rect_fixture_connector_plug \
  --connector-visual-detail shell
```

生成单个资产示例：

```bash
python \
  scripts/generate_insert_assets_rectangular_fixture.py \
  --shape octagon \
  --clearance-mm 0.5 \
  --asset-id-suffix rect_fixture
```

生成随机 clearance 示例：

```bash
python \
  scripts/generate_insert_assets_rectangular_fixture.py \
  --shape all_regular \
  --random-clearance-mm 0.01 2.0 \
  --num-random-clearances 5 \
  --random-clearance-seed 42 \
  --asset-id-suffix rect_fixture_rand
```

## 验证命令

验证当前 44 个 baseline 资产：

```bash
ids=()
for d in dexjoco/dexjoco/sim/envs/xmls/insertjoco_assets/*; do
  asset_id="${d##*/}"
  if [[ "$asset_id" == *_rect_fixture_connector_plug ]] || \
     [[ "$asset_id" == *_rect_fixture && "$asset_id" != usb_a* && "$asset_id" != type_c* ]]; then
    ids+=(--asset-id "$asset_id")
  fi
done

python \
  scripts/validate_insert_assets.py \
  "${ids[@]}" \
  --report-dir docs/reports/insert_asset_validation/current_rect_fixture_44
```

当前报告：

```text
docs/reports/insert_asset_validation/current_rect_fixture_44/validation_report.csv
docs/reports/insert_asset_validation/current_rect_fixture_44/validation_report.yaml
```

最新迁移后全仓库 50 个资产报告：

```text
docs/reports/insert_asset_validation/xwg_rl_asset_compiler_fix_62/validation_report.csv
docs/reports/insert_asset_validation/xwg_rl_asset_compiler_fix_62/validation_report.yaml
```

单独验证 regular 42：

```text
docs/reports/insert_asset_validation/rect_fixture_42/validation_report.csv
```

单独验证 connector 2：

```text
docs/reports/insert_asset_validation/connectors_single_clearance_0p5_20260708/validation_report.csv
```

## Env Smoke Test

Regular 42 env smoke：

```bash
python \
  scripts/smoke_insertjoco_asset_batch.py \
  --asset-glob '*_rect_fixture' \
  --modes single bimanual \
  --steps 2 \
  --report-dir docs/reports/insert_asset_env_smoke/rect_fixture_42 \
  --save-per-asset-renders \
  --sample-clearance-token 1mm
```

Connector 2 env smoke：

```bash
python \
  scripts/smoke_insertjoco_asset_batch.py \
  --asset-glob '*_rect_fixture_connector_plug' \
  --modes single bimanual \
  --steps 2 \
  --report-dir docs/reports/insert_asset_env_smoke/connectors_single_clearance_0p5_20260708 \
  --save-per-asset-renders \
  --sample-clearance-token 0p5mm
```

当前报告：

```text
docs/reports/insert_asset_env_smoke/rect_fixture_42/env_smoke_report.csv
docs/reports/insert_asset_env_smoke/connectors_single_clearance_0p5_20260708/env_smoke_report.csv
```

最新迁移后全仓库 50 个资产 env smoke 报告：

```text
docs/reports/insert_asset_env_smoke/xwg_rl_asset_smoke_62/env_smoke_report.csv
docs/reports/insert_asset_env_smoke/xwg_rl_asset_smoke_62/env_smoke_report.yaml
```

## Overview 生成

生成 connector overview：

```bash
python \
  scripts/make_insert_asset_overview.py \
  --asset-glob '*_rect_fixture_connector_plug' \
  --views profile tip front top \
  --out-prefix docs/pics/generated_insert_assets/connectors_connector_plug_2_overview \
  --title 'connector_plug 2 variants'
```

Regular overview 可以用同一脚本生成：

```bash
python \
  scripts/make_insert_asset_overview.py \
  --asset-glob '*_rect_fixture' \
  --views profile front top \
  --out-prefix docs/pics/generated_insert_assets/rect_fixture_42_overview \
  --title 'rect_fixture 42 variants'
```

注意：如果 `docs/pics/generated_insert_assets/` 中混有旧 connector simple 目录，上面的 regular glob 会误匹配 connector simple。当前清理后的目录没有这个问题。若要生成 `env_single_front` 或 `env_bimanual_ego` overview，需要先用 env smoke 脚本重新生成 per-asset env render。

## Insertion Animation 生成

生成单个资产的 peg-to-socket 插入动画：

```bash
python \
  scripts/render_insert_asset_animation.py \
  --asset-id square_clearance_1mm_rect_fixture \
  --view demo \
  --fps 24 \
  --height 768 \
  --width 768
```

输出：

```text
docs/pics/generated_insert_assets/square_clearance_1mm_rect_fixture/insertion_demo.mp4
docs/pics/generated_insert_assets/square_clearance_1mm_rect_fixture/insertion_demo.gif
docs/pics/generated_insert_assets/square_clearance_1mm_rect_fixture/insertion_demo_contact_sheet.png
```

该脚本直接使用资产的 preview scene 和 `metadata.yaml`，按 kinematic trajectory 移动 peg freejoint。轨迹仅用于视觉演示，不代表策略控制过程或物理闭环插入。

只生成 GIF、不生成 mp4 和 contact sheet：

```bash
python \
  scripts/render_insert_asset_animation.py \
  --asset-id square_clearance_1mm_rect_fixture \
  --view demo \
  --fps 18 \
  --height 512 \
  --width 512 \
  --no-mp4 \
  --no-contact-sheet
```

## InsertJoco 环境中使用

当前环境支持通过 `asset_id` 接入生成资产。

示例：

```python
from dexjoco.sim.envs.panda_bimanual_assembly_env import PandaSingleAssemblyGymEnv

env = PandaSingleAssemblyGymEnv(
    asset_id="square_clearance_1mm_rect_fixture",
)
```

Connector 示例：

```python
from dexjoco.sim.envs.panda_bimanual_assembly_env import PandaBimanualAssemblyGymEnv

env = PandaBimanualAssemblyGymEnv(
    asset_id="usb_a_clearance_0p5mm_rect_fixture_connector_plug",
)
```

环境会根据 `metadata.yaml` 读取 body、geom、site 名称，并在需要时生成 asset-specific arena XML 到：

```text
dexjoco/dexjoco/sim/envs/xmls/generated_insert_arenas/
```
