# ACT policy

This package is the complete ACT policy unit for InsertJoco:

- `conversion.py`: benchmark raw episodes to ACT HDF5 conversion.
- `process_data.py`, `process_data.sh`: ACT-specific conversion command.
- `training.py`, `data.py`, `checkpoint.py`: ACT training pipeline.
- `train.py`, `train.sh`: ACT-specific training command.
- `inference.py`, `deploy_policy.py`, `deploy_policy.sh`: ACT input mapping,
  inference and model server built on the benchmark WebSocket transport.
- `configs/`: ACT processing and training configuration.
- `deploy_policy.yml`: deployment and input configuration.
- `robotwin_adapter.py`: configuration-only bridge to the upstream model.
- `third_party/robotwin/ACT/`: unmodified RoboTwin ACT source.

Collection and evaluation rollouts intentionally live in `benchmark`.

## 双终端评测

终端 A 只运行 ACT 模型服务：

```bash
CONDA_ENV=forcejoco-mjlab bash policy/ACT/deploy_policy.sh \
  --checkpoint outputs/act/circle_2mm_100ep_collision_v2/selected.ckpt \
  --trace-io
```

终端 B 拥有 InsertJoco 仿真环境并运行 evaluator：

```bash
CONDA_ENV=forcejoco-mjlab bash policy/ACT/eval_client.sh circle \
  --episodes 20 \
  --output-dir outputs/act/manual_circle_eval
```

将 `circle` 换成 `round` 即可评测 official round。`deploy_policy.sh`
只负责“接收观测 -> ACT 推理 -> 返回 action chunk”；`eval_client.sh`
负责 reset、采集并发送观测、执行返回动作、判断成功和保存视频。
`--trace-io` 会在服务端打印每次收到的 request、输入字段及其 shape、
返回 action chunk 的 shape 和推理耗时，不会打印图像数组。逐 step
通信延迟、动作执行诊断和环境诊断写入 `steps.jsonl`。
