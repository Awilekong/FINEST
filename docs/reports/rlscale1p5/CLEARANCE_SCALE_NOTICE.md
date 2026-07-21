# Clearance Scale Notice

日期：2026-07-21

## 修正内容

V2 资产的 `sim_scale=1.5` 用于主体几何，但 benchmark clearance 应是缩放后仍保持的
绝对毫米值。旧生成器错误地执行了：

```text
old_clearance_exported = clearance_mm * 1.5
```

当前生成器执行：

```text
geometry_exported = nominal_geometry * 1.5
clearance_exported = clearance_mm
socket_inner = scaled_peg_outer + clearance_exported
```

| 资产标签 | 旧 run 实际 clearance | 修正后实际 clearance |
| ---: | ---: | ---: |
| 2 mm | 3 mm | 2 mm |
| 1 mm | 1.5 mm | 1 mm |
| 0.5 mm | 0.75 mm | 0.5 mm |
| 0.1 mm | 0.15 mm | 0.1 mm |
| 0.05 mm | 0.075 mm | 0.05 mm |
| 0.02 mm | 0.03 mm | 0.02 mm |
| 0.01 mm | 0.015 mm | 0.01 mm |

## 实验解释

2026-07-21 本次重新生成之前，`docs/reports/rlscale1p5/` 下使用 generated V2 资产的
regular 和 connector RL run 均采用旧的放大 clearance。模型、视频和曲线保留作为调试
历史，但其 clearance 标签必须按上表换算，不能直接进入修正后的正式 benchmark 表。
原始 upstream round 资产不由该生成器创建，不受此问题影响。

首次 fixed-socket T1 from-scratch run 在发现问题后停止，状态为
`stopped_due_to_clearance_scale_audit`，不得作为正式 T1 结果。

## 修正后验证

- 37/37 metadata 尺寸审计通过。
- 37/37 MJCF、fit、wall contact 和 bottom contact 验证通过。
- 37 个资产的 single/bimanual 环境 smoke 共 74/74 通过。
- 37 个静态预览、环境截图、插入 GIF 和 contact sheet 已重新生成。

报告位置：

```text
docs/reports/rlscale1p5/asset_validation_v2_absolute_clearance_20260721/
docs/reports/rlscale1p5/asset_env_smoke_v2_absolute_clearance_20260721/
```
