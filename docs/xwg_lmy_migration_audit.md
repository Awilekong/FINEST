# xwg / lmy-dev 向 main 的迁移审计

## 审计目标

本审计不以“代码看起来实现了相同功能”为通过标准，而以如下效果为目标：先把来源分支完整合入，
再为当前 `main` 的配置、资产合同和训练后端做兼容改造。允许实现结构不同，但任务集合、训练语义、
观测与动作合同、奖励、成功条件、随机化、资产和可运行入口不能静默缺失或漂移。

审计基线为 `main` 的 `5ca0979`、`xwg` 的 `0789d25`、`lmy-dev` 的 `7a12eb3`。工作树中原有的
ACT 和其他未提交修改均视为用户工作，不在审计中回退或覆盖。

## Git 与文件级结论

- `main` 不是一个保留 `xwg` merge ancestry 的真实 merge；merge-base 为 `9ec0545`，`xwg` 的提交
  在 cherry 比较中均显示为内容已被拣选或改写。因此不能只靠提交图证明迁移完整。
- 对 `xwg` 相对 merge-base 的 508 个变更路径逐项分类：337 个在当前工作树中内容相同，61 个由
  当前统一资产/训练合同兼容改写，110 个主要是历史实验产物、旧脚本或已被紧凑配置取代的路径。
- 37 套 V2 通用资产的核心 XML/STL、10 套 regular-shape CPU 配置及 connector CPU 配置与来源
  内容一致。USB-A、Type-C 的旧展开式 MJLab YAML 被当前紧凑 schema 取代；组合并解析后的任务、
  reset/noise、训练预算和评估语义一致。
- charger/gear 的 76 个来源 OBJ/JSON 文件逐字节一致；专用资产通过当前 schema 0.4 元数据接入，
  没有重新生成几何或用近似形状替代。

上述 110 个“未原样复制”的路径不能被简单解释为功能缺失：其中可执行产品能力通过下方任务矩阵、
配置组合和运行回归验证；历史日志、视频、checkpoint、WandB 离线目录及旧归档继续排除在版本控制外。

## 最终任务与后端矩阵

| 任务族 | 正式配置根 | CPU/SB3 | MJLab GPU | 来源语义 |
| --- | --- | --- | --- | --- |
| charger | `task_config/charger_insert/sb3/default/` | 是 | 否，显式拒绝 | `lmy-dev` |
| 18 齿 gear | `task_config/gear_insert/sb3/default/` | 是 | 否，显式拒绝 | `lmy-dev` |
| main 圆孔 | `task_config/single_arm_insert/sb3/default/`、`task_config/single_arm_insert/mjlab/default/` | 是 | 是 | `main` |
| regular shapes | `task_config/regular_shape_insert/sb3/` | 是 | 否 | `xwg` |
| USB-A | `task_config/usb_a_insert/sb3/` | 是 | 是 | `xwg` |
| Type-C | `task_config/type_c_insert/sb3/` | 是 | 是 | `xwg` |

迁移前混用的专用任务与 connector 配置根已删除，避免同一配置出现两套路径。两个 backend
统一训练入口支持：

```text
script.sh [--dry-run] [train.yaml] [Hydra args...]
```

regular-shape 与 USB-A CPU 根包含多个实验谱系，必须显式给出 `train.yaml`；其余唯一产品配置有默认值。
入口会拒绝根目录外 YAML、缺少三文件的 profile，以及 CPU/MJLab 后端类型不匹配。

## 审计中发现并修复的问题

### lmy-dev 契约漂移

1. gear 的 27 维 actor 观测曾被重排为 `base + phase + previous_action`，与来源的
   `base[0:19] + previous_action[19:25] + phase[25:27]` 不兼容。现已恢复来源顺序；charger 保留
   来源的 `base[0:19] + phase[19:21] + previous_action[21:27]`。
2. charger/gear 的 `eval_video.evaluations_per_training` 曾从来源的 30 改为 5，现恢复为 30。
3. gear 的 `task_variant` 恢复为 `gear_insertion_source_aligned`。
4. gear 来源日志字段 `reward_phase` 在统一 reward 实现中曾只剩 `reward_yaw_alignment`。现同时暴露
   两个名称，但兼容别名在标量奖励求和后加入，不会重复计奖。

固定 seed 的 50 个零动作 step 与来源分支标量奖励一致：charger 为
`0.494486434538437`，gear 为 `0.5037660353232413`。

### Type-C MJLab reset 不稳定

原 `main` 与 `xwg` 在 Type-C、seed 17 下都可在 reset 后产生超过 5000 的 peg qacc；128 worlds
通常有 1–4 个失败 world，第一次零动作 step 会触发 qacc invalid，并把同批健康 world 同步截断。
只增加 settle 时间、修改质量或夹爪宽度均不能稳定消除问题。

当前实现保留原 5000 qacc 阈值和全部随机化。初次同步 settle 后按原 safety invariant 检查所有
world；只把失败 world 恢复到 home/pregrasp、清零该 world 全部 qvel、对原目标重新求 IK、重新采样
held offset 并放回 peg，然后进行全 rank 同步 settle 和全量复检，最多重试 5 次。失败仍会抛出带
world ID 和最大 qacc 的错误，不会静默放行。reset 内的拒绝次数通过
`reset_invariant_violations` 上报，但不是 episode termination。

定点验收使用 Type-C、128 worlds、seed 17、3 个零动作 step：初次检测 1 个失败 world，一次局部
重抓取后最大 peg qacc 为 `2561.2268 < 5000`，无 terminated/truncated，诊断准确报告 1 次拒绝。

## 回归证据与复查命令

配置和入口：

```bash
pytest -q test/envs/test_insert_training_profiles.py \
  test/envs/test_specialized_insert_tasks.py \
  test/script/test_single_arm_insert_entrypoints.py
```

CPU 合同与训练回归：

```bash
pytest -q test/benchmark/test_insertjoco_contract.py \
  test/envs/test_insert_assets.py test/envs/test_single_arm_insert_*.py
```

GPU/MJLab 合同与 Type-C 定点复现：

```bash
conda run --no-capture-output -n forcejoco-mjlab \
  pytest -q test/envs/test_single_arm_insert_mjlab_*.py
conda run --no-capture-output -n forcejoco-mjlab \
  python script/smoke/smoke_single_arm_insert_mjlab_connectors.py \
  --asset-id type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v2 \
  --num-envs 128 --steps 3 --seed 17 --device cuda:0
```

静态与补丁完整性：

```bash
ruff check benchmark envs policy script test
git diff --check
```

审计结论只覆盖仓库内代码、配置和可重复 smoke，不把来源分支中的历史训练日志或 checkpoint
重新提交为产品代码。旧 checkpoint 是否达到来源成功率仍应按其任务/资产/配置指纹单独评估。
