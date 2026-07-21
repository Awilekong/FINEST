# 1.5 Scale V2 Asset Design

日期：2026-07-14（2026-07-21 更新 fixed socket 与 absolute clearance）

## 配置边界

- `configs/assets/asset_spec.yaml`：保留原 4.5-scale 展示资产规格。
- `configs/assets/asset_spec_rlscale1p5.yaml`：新的 1.5-scale RL 资产规格和唯一几何来源。
- `configs/rl/regular_5shape_training.yaml`：只保存训练超参、profile 和 triangle 的训练覆盖项。
- 新资产统一使用后缀 `rect_fixture_rlscale1p5_v2`，旧 1.5 checkpoint 不会静默加载新几何。

## Round 坐标对齐

所有数值均为 MuJoCo 导出后的局部坐标。

| 项目 | 原始 round | 旧 generated 1.5 v1 | 新 generated 1.5 v2 |
| --- | ---: | ---: | ---: |
| peg body root | `z=0` | `z=0` | `z=0` |
| physical insert tip | `z=0.0045 m` | `z=0` | `z=0.0045 m` |
| RL grasp site | `z=0.0645 m` | `z=0.0600 m` | `z=0.0645 m` |
| insertable collision | `[0.0045, 0.0495] m` | `[0, 0.0450] m` | `[0.0045, 0.0495] m` |
| handle collision | `[0.0495, 0.0795] m` | `[0.0450, 0.0750] m` | `[0.0495, 0.0795] m` |
| socket base | `[0, 0.0045] m` | `[0, 0.0045] m` | `[0, 0.0045] m` |

原始 round 的 `socket_site=0.009 m` 不是物理孔底平面；其成功 reward 使用 socket body root。
V2 把 `socket_bottom_site` 明确定义在 base top，即 `z=0.0045 m`。环境的目标 root
统一按 `socket_bottom_site - peg_tip_local` 计算，所以 V2 完全插入时 peg/socket body root 对齐，
同时 peg tip 与 socket bottom site 对齐。

`scripted_residual` 的最终抓取目标也改为：

```text
socket_bottom + socket_rotation * (grasp_local - tip_local)
```

这个公式同时兼容旧 `tip_local=0` 资产和新的 round-compatible V2 资产。

## Absolute Clearance

`sim_scale=1.5` 只用于把 peg、长度、底座和其他主体几何对齐到 RL baseline；benchmark
名称中的 clearance 是缩放完成后在 MuJoCo 中保留的绝对间隙，不再乘 `sim_scale`：

```text
peg_exported_size = peg_nominal_size * 1.5
clearance_exported = clearance_mm * 0.001
socket_inner_exported_size = peg_exported_size + clearance_exported
```

例如 regular peg 的导出尺度为 12 mm，`0.5 mm` socket 内孔尺度为 12.5 mm；USB-A
为 `18.0 x 6.75 mm -> 18.5 x 7.25 mm`；Type-C 为
`12.6 x 3.9 mm -> 13.1 x 4.4 mm`。clearance 是两个完整轮廓尺度之差，因此每侧
几何间隙为 clearance 的一半。

2026-07-21 之前的 V2 生成器曾把 clearance 一起乘以 1.5，旧 RL run 中标注的
`2/1/0.5/0.1 mm` 实际分别为 `3/1.5/0.75/0.15 mm`。这些旧结果保留用于调试历史，
但不得作为修正后 benchmark 的同名结果。详见 `docs/reports/rlscale1p5/CLEARANCE_SCALE_NOTICE.md`。

## Fixed Socket 与 Reset 随机化

V2 socket 在 RL 环境中是零关节的 fixed body，与原始 round 的
`industreal_tray_insert_round_peg_8mm_fixed.xml` 对齐。接触力不能推动或旋转 socket。

每个 episode reset 时，环境仍会先采样桌面高度、socket XY 和 socket yaw，再通过
`model.body_pos/body_quat` 设置 fixed body 的静态位姿并调用 `mj_forward`。因此随机化发生在
episode 开始前，episode 内 socket 保持固定；observation step noise 只改变策略观测，不改变
真实或渲染的 socket 位姿。

2026-07-21 回归结果：7 个代表资产均为 `socket_free=False`、`body_joint_count=0`；两个 seed
可生成不同 XY/yaw；施加 `100 N` 与 `10 N·m` 外力并推进物理后，socket 平移和旋转均为 0。

## Connector Collision V2

旧 connector collision 把整个 plug 外轮廓作为一个实心 convex mesh。它可以做简单外轮廓
插入，但无法再加入 socket tongue，因为 tongue 会与实心 plug 永久相交。

V2 使用以下分解：

| 部件 | USB-A | Type-C |
| --- | --- | --- |
| plug metal shell | convex box wall pieces | convex box wall pieces |
| plug tongue | collision enabled | 不存在 |
| receptacle tongue | collision enabled | collision enabled |
| contact pads | visual-only | visual-only，位于 plug 内壁上下两侧 |
| rear handle | convex mesh collision | convex mesh collision |
| socket outer wall | wall pieces | wall pieces |
| socket bottom | convex profile mesh | convex profile mesh |

Type-C plug 保持空心，receptacle 中心 tongue 可以进入 plug 内部。USB-A 的 plug/receptacle
tongue 位于相反的 Y 偏置，居中插入时不会互相穿透。contact pads 很薄，不单独加入 collision，
避免大量小接触面降低 MuJoCo 稳定性。

Connector 的 `socket_entry_site` 按各自孔壁高度定义，而不是复用 regular 的 25 mm 孔深：

| 资产 | 名义 entry 高度 | 1.5 scale 导出高度 |
| --- | ---: | ---: |
| USB-A | `3 + 12 = 15 mm` | `0.0225 m` |
| Type-C | `3 + 6.2 = 9.2 mm` | `0.0138 m` |

Type-C 视觉轮廓仍使用 8 段圆角，碰撞轮廓使用 2 段圆角。最初让视觉与碰撞都使用
8 段时，peg/socket 各约 34 个 wall pieces，在双环境 rollout 中产生约 320 个 contact、
1287 个约束并触发 MuJoCo stack overflow。降低碰撞细分后，外观不变，碰撞壳缩减为约
10 个凸 wall pieces；`2 env x 1024 steps` 的 PPO smoke 已通过。

## 当前资产

Regular：`circle/square/triangle_upright/pentagon/octagon`，各有
`2/1/0.5/0.1/0.05/0.02/0.01 mm` 七档 clearance。

Connector：`usb_a/type_c`，均固定 `0.5 mm`。

总计 37 个 V2 资产，位置：

```text
dexjoco/dexjoco/sim/envs/xmls/insertjoco_assets/*_rlscale1p5_v2/
docs/pics/generated_insert_assets/*_rlscale1p5_v2/
```

验证报告：

```text
docs/reports/rlscale1p5/asset_validation_v2_absolute_clearance_20260721/validation_report.csv
docs/reports/rlscale1p5/asset_validation_v2_absolute_clearance_20260721/dimension_audit.csv
docs/reports/rlscale1p5/asset_env_smoke_v2_absolute_clearance_20260721/env_smoke_report.csv
```

结果：37/37 clearance 精确审计、MJCF compile、preview compile、居中 fit、侧向 wall
contact、bottom contact 通过；37/37 socket XML 不含 freejoint。Panda 环境 single/bimanual
共 74/74 smoke case 通过，所有静态预览、环境截图和插入 GIF 已按修正后的孔径重绘。
