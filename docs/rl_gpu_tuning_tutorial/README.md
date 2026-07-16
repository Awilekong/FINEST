# GPU 并行强化学习调参实验室

这是一个无构建步骤、无第三方前端依赖的交互式中文教程。内容覆盖 GPU 并行 PPO 的批量代数、
样本效率、PPO/GAE、recurrent rollout、多卡扩展、指标诊断、实验设计和 ForceBench 四卡实战。

在项目根目录启动本地静态服务器：

```bash
python -m http.server 8000 --directory docs/rl_gpu_tuning_tutorial
```

然后访问 `http://127.0.0.1:8000/`。也可以直接用浏览器打开 `index.html`；本地 HTTP 方式对
剪贴板功能的兼容性更好。

教程完全离线运行，只有末尾的一手资料链接需要联网。学习进度与答题记录保存在浏览器的
`localStorage`，不会写入项目目录。

文件职责：

- `index.html`：课程结构、正文和交互控件。
- `styles.css`：响应式视觉与 SVG 图表样式。
- `core.js`：可独立测试的配方计算、PPO objective、扩展模型和新机器推荐逻辑。
- `app.js`：DOM 交互、SVG 可视化、诊断器、进度和测验。

教程中的 ForceBench 数据来自 [`../mjlab_gpu_migration.md`](../mjlab_gpu_migration.md)，未记录的
实验耗时会明确显示为“未记录”，不会用估算值补齐。

纯计算逻辑可以独立验证：

```bash
node docs/rl_gpu_tuning_tutorial/core.test.js
```
