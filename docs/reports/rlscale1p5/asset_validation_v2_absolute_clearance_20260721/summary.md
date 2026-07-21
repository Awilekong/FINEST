# V2 Absolute-Clearance Asset Validation

日期：2026-07-21

主体几何保持 `sim_scale=1.5`，clearance 改为缩放后的绝对毫米值
(`clearance_scale=1.0`)。正式资产仍为 35 个 regular variants 和 2 个 connector，
asset id 不变。

## 代表尺寸

| Asset | Peg exported profile | Socket inner profile | Actual clearance |
| --- | ---: | ---: | ---: |
| regular 0.5 mm | 12.0 mm | 12.5 mm | 0.5 mm |
| USB-A | 18.0 x 6.75 mm | 18.5 x 7.25 mm | 0.5 mm |
| Type-C | 12.6 x 3.9 mm | 13.1 x 4.4 mm | 0.5 mm |

## 结果

- Dimension audit：37/37 passed。
- Asset validator：37/37 passed。
- Panda env smoke：74/74 passed（37 assets x single/bimanual）。
- Regression tests：9/9 targeted tests passed；final focused rerun 8/8 passed。
- Visuals：37 套 preview、env render、insertion GIF、contact sheet 已覆盖更新。

## 文件

```text
dimension_audit.csv
validation_report.csv
validation_report.yaml
validation.log
render_previews.log
animation_logs/
../asset_env_smoke_v2_absolute_clearance_20260721/env_smoke_report.csv
```
