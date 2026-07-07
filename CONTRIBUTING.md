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

## PR 要求

每个 PR 必须说明：

- 这次改了什么。
- 为什么要这样改。
- 如何验证。
- 是否影响 MuJoCo 环境、控制器、奖励函数、训练脚本或评估脚本。
- 是否新增或依赖大文件。

涉及强化学习、仿真资产、控制器参数、奖励函数或 reset 逻辑的 PR，需要额外说明：

- 对齐的基线或参考来源。
- 关键参数变化。
- 验收指标，例如成功率、rollout 视频、力曲线或稳定性统计。
- 训练日志、checkpoint 和视频的存放位置，但不要把它们直接提交到 Git。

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
