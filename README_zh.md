# FINEST

FINEST 是面向接触丰富的精密插入与装配任务的 MuJoCo 平台，整合任务资产、CPU/SB3 与 GPU/MJLab 专家策略、示范采集、模仿学习适配和统一评测。

[English](README.md) · [中文文档](docs/zh/index.md) · [发布范围](docs/release_scope.md) · [验证记录](docs/validation.md)

## 本次发布

- 五类任务：规则几何插入、USB-A/Type-C 接头插入、充电器插入、齿轮插入、齿轮装配。
- 规则几何和接头在已有 V3 的规格上采用 V3 资产；支持 CPU/SB3 和 GPU/MJLab 两条工程路径。
- `insert_only` 是正式流程；`grasp_then_insert` 为实验功能。
- 策略适配包括 ACT、DP、RDP、纯视觉 ViTacFormer 和 π0.5。
- 公共接口贯通采集、策略服务和评测；基本指标为成功率、仿真用时以及全回合处理后腕力/力矩峰值。

本次是代码与运行流程的工程发布。支持矩阵表示接入范围，不等于每个任务和策略组合都已有成功率实测。发布不要求同时提供数据集、训练权重或完整性能复现；实际验证结果单独记录。

## 开始使用

从仓库根目录运行：

```bash
conda env create -f envs/environment.yml
conda activate finest
python -m script.rl.train \
  --config config/regular_insert/sb3/default/train.yaml --resolve
```

采集或训练前设置仓库之外的绝对路径：

```bash
export FINEST_DATA_ROOT=/absolute/path/to/finest/data
export FINEST_MODEL_ROOT=/absolute/path/to/finest/models
export FINEST_OUTPUT_ROOT=/absolute/path/to/finest/outputs
export FINEST_CACHE_ROOT=/absolute/path/to/finest/cache
```

环境、GPU 路径和 smoke 验证见[中文指南](docs/zh/guide.md)。新版本使用 FINEST 接口和制品契约，不承诺兼容开发阶段的旧配置、数据或 checkpoint。

开发规范见 [CONTRIBUTING.md](CONTRIBUTING.md)，依赖和资产来源见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。本项目 MIT 许可证不覆盖第三方各自的许可条款。
