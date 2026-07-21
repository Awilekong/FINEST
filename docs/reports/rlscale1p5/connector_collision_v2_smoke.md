# Connector Collision V2 Smoke

日期：2026-07-14

## 资产

- `usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2`
- `type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v2`

两者均由 `configs/assets/asset_spec_rlscale1p5.yaml` 生成。USB-A 使用空心 plug shell、
plug tongue 和 socket tongue；Type-C 使用空心 plug shell 和 socket center tongue，
不包含 plug center tongue。接点为 visual-only。

## 结果

| 检查 | USB-A | Type-C |
| --- | --- | --- |
| MJCF / preview compile | PASS | PASS |
| centered fit，无 tongue 穿透 | PASS | PASS |
| lateral wall contact | PASS | PASS |
| bottom contact | PASS | PASS |
| Panda single-arm reset/step/render | PASS | PASS |
| SB3 PPO，2 env，1024 steps | PASS，17.386 s | PASS，14.887 s |

PPO smoke 使用 CPU、`SubprocVecEnv`、`n_steps=256`、`batch_size=512`、`n_epochs=1`。
这是执行路径和数值稳定性检查，不用于衡量已学习 success；随机初始 policy 在这 1024 steps
内的 success rate 为 0 属于预期。

完整 12 资产静态结果见 `asset_validation_v2/validation_report.csv`。
