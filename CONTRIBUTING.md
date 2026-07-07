# InsertJoco 协作规范

本文档规定本仓库的多人协作方式。目标是让 `main` 始终保持可运行、可复现、可回退，每个人的开发过程都可以被审查。

## 分支约定

- `main` 是稳定主线，只放已经审核和验证过的代码。
- 每个人从最新 `main` 创建自己的开发分支，不直接在 `main` 上开发。
- 推荐分支命名：
  - `Pengwei/<topic>`：个人长期开发或实验分支。
  - `feature/<topic>`：明确的新功能。
  - `fix/<topic>`：缺陷修复。
  - `docs/<topic>`：文档或流程修改。

创建新分支前先同步主线：

```bash
git fetch origin
git switch main
git pull --ff-only origin main
git switch -c feature/your-topic
```

## 提交流程

1. 在自己的分支完成修改。
2. 提交前检查工作区，确认没有误提交日志、数据集、checkpoint 或视频。
3. 推送分支到远程。
4. 从开发分支向 `main` 创建 Pull Request。
5. PR 至少经过 1 个审批后再合并。
6. 合并后删除已经完成的临时功能分支。

常用命令：

```bash
git status --short --branch
git diff --check
git add <files>
git commit -m "feat: describe the change"
git push -u origin feature/your-topic
```

## Commit message 规范

每次 commit 使用简化的 Conventional Commits 格式：

```text
<type>(<scope>): <summary>
```

其中 `scope` 可以省略：

```text
<type>: <summary>
```

推荐 `type`：

- `feat`：新增功能。
- `fix`：修复问题。
- `docs`：文档修改。
- `refactor`：不改变外部行为的代码整理。
- `test`：新增或修改测试。
- `chore`：依赖、配置、仓库维护等杂项。
- `ci`：持续集成相关修改。
- `perf`：性能相关修改。
- `revert`：回滚历史提交。

推荐 `scope` 使用小写英文短词，例如 `rl`、`env`、`controller`、`eval`、`asset`、`docs`。

`summary` 要求：

- 用一句话说明这次提交做了什么。
- 可以写中文或英文，但同一个 PR 内尽量保持一致。
- 不写句号结尾。
- 不写含糊描述，例如 `update`、`fix bug`、`misc changes`。

示例：

```text
feat(rl): add SB3 PPO training script
fix(controller): reduce gripper slip during insertion
docs(workflow): add changelog policy
chore: sync InsertJoco local snapshot
```

如果一次修改很大，commit body 里补充原因和验证方式：

```text
feat(eval): add wrist force rollout video

Reason:
Need to inspect six-axis wrist force during policy rollout.

Verification:
python scripts/eval_single_arm_insert_matrix_video.py --help
```

## PR 要求

每个 PR 必须说明：

- 这次改了什么。
- 为什么要这样改。
- 如何验证。
- 是否影响 MuJoCo 环境、控制器、奖励函数、训练脚本或评估脚本。
- 是否新增或依赖大文件。
- 是否已经按需更新 `CHANGELOG.md`。

涉及强化学习、仿真资产、控制器参数、奖励函数或 reset 逻辑的 PR，需要额外说明：

- 对齐的基线或参考来源。
- 关键参数变化。
- 验收指标，例如成功率、rollout 视频、力曲线或稳定性统计。
- 训练日志、checkpoint 和视频的存放位置，但不要把它们直接提交到 Git。

## Changelog 规范

仓库根目录的 `CHANGELOG.md` 用来记录合入 `main` 的重要变化。所有准备合入 `main` 的 PR，都需要判断是否更新 changelog。

需要更新 `CHANGELOG.md` 的情况：

- 新增、删除或改变用户会调用的脚本。
- 改变 MuJoCo 环境、资产、reset、观测、动作、reward 或 termination。
- 改变控制器参数、夹爪参数、接触参数或训练默认参数。
- 新增训练、评估、视频、力曲线、日志分析等工作流。
- 改变团队协作流程、分支策略或发布规则。

通常不需要更新 `CHANGELOG.md` 的情况：

- 修正错别字、注释或无行为变化的小文档修改。
- 只调整格式且不改变含义。
- 临时实验分支上的中间 commit，尚未准备合入 `main`。

添加记录时，把条目写到 `## Unreleased` 下对应分类：

```markdown
## Unreleased

### Added

- Add matrix rollout evaluation videos for randomized single-arm insertion.
```

分类建议：

- `Added`：新增能力。
- `Changed`：已有行为变化。
- `Fixed`：问题修复。
- `Removed`：删除能力或文件。
- `Docs`：协作流程、说明文档或使用方式变化。

每条记录写面向使用者的结果，不写内部流水账。训练日志、checkpoint 和视频仍然不要提交到 Git，只在 changelog 或 PR 中写清楚外部路径和生成方式。

## 大文件规则

不要提交以下内容到仓库：

- 训练日志和 TensorBoard 文件。
- SB3 checkpoint、模型权重、临时快照。
- rollout 视频、评估视频、矩阵拼接视频。
- 数据集、缓存、仿真输出目录。
- 本地调试生成的临时文件。

如果确实需要共享大文件，在 PR 描述里写清楚外部存放位置、生成命令和对应 commit，不要直接放进 Git 历史。

## main 分支原则

`main` 必须满足：

- 可以被新成员作为开发起点。
- 不包含个人本地路径依赖。
- 不包含未解释的大文件或临时实验结果。
- 重要行为变化有文档或 PR 说明。

管理员会在 GitHub 上启用 `main` 分支保护：通过 PR 合并、至少 1 个审批、禁止删除和强推。
