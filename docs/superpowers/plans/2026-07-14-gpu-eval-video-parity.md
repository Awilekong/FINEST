# GPU Eval Video Parity Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the CPU video sidecar used by MJX-Warp training with batched deterministic GPU evaluation and CPU-only state replay rendering that exactly preserves the CPU evaluator's files, anchors, six-axis force overlay, metrics, WandB integration, and interrupt behavior.

**Architecture:** Move backend-independent video/metric primitives into one package module consumed by both SB3 and GPU evaluation. Add a GPU video module that runs batched MJX-Warp episodes, captures only selected trajectories, then streams those GPU-produced states through MuJoCo's CPU renderer without stepping CPU physics. Version and serialize asynchronous tasks, process one task at a time with visible progress, and terminate the complete launch process tree on interruption.

**Tech Stack:** Python 3.11, Hydra/OmegaConf, JAX, MJX-Warp, MuJoCo Playground, PyTorch/TorchScript, RSL-RL, imageio/ffmpeg, Pillow, matplotlib, WandB, pytest, Ruff.

---

## File structure

- Create `dexjoco/dexjoco/training/single_arm_insert_visualization.py`: the only definitions of overlay colors/layout, socket markers, metric CSV schema, writer helpers, and reward plotting.
- Create `dexjoco/dexjoco/training/gpu_video.py`: batched MJX-Warp rollout, GPU diagnostics extraction, selected trajectory capture, state replay rendering, and one complete GPU video task.
- Modify `scripts/eval_single_arm_insert_sb3.py`: import shared visualization helpers while preserving CPU behavior.
- Modify `dexjoco/dexjoco/training/policy_export.py`: export deterministic action plus the exact normalized actor observation.
- Modify `dexjoco/dexjoco/training/single_arm_insert_config.py` and `configs/single_arm_insert/train.yaml`: add `render_episodes`, resolve `device=auto`, and forbid CPU fallback for GPU video.
- Modify `dexjoco/dexjoco/training/async_video.py`: replace CPU rollout with versioned GPU tasks, one-at-a-time queue state, progress, WandB parity, and cancellation.
- Modify `dexjoco/dexjoco/training/rsl_rl_extensions.py` and `scripts/train_single_arm_insert_rsl_rl.py`: pass GPU task provenance and distinguish normal drain from interruption.
- Modify `scripts/train_single_arm_insert.py` and `scripts/train_single_arm_insert_gpu.sh`: forward termination to every descendant process.
- Modify focused tests under `scripts/test_single_arm_insert_*.py`; create `scripts/test_single_arm_insert_gpu_video.py` for the new backend boundary.
- Modify `docs/single_arm_insert_gpu_training.md`, `docs/single_arm_insert_hydra_wandb.md`, and `CHANGELOG.md` after behavior is verified.

### Task 1: Extract one shared CPU-compatible visualization contract

**Files:**
- Create: `dexjoco/dexjoco/training/single_arm_insert_visualization.py`
- Modify: `scripts/eval_single_arm_insert_sb3.py:24-138, 236-384`
- Modify: `scripts/test_single_arm_insert_sb3.py:143-184, 220-252`

- [ ] **Step 1: Write failing imports and parity tests**

Move test imports to the wished-for package API and add marker/schema assertions:

```python
from dexjoco.training.single_arm_insert_visualization import (
    EVAL_METRIC_FIELDS,
    OBSERVED_SOCKET_COLOR,
    TRUE_SOCKET_COLOR,
    PolicyVideoOverlay,
    metric_row,
    socket_markers,
)

def test_shared_socket_markers_keep_cpu_colors_and_positions():
    markers = socket_markers(
        true_position=np.array([1.0, 2.0, 3.0]),
        observed_position=np.array([4.0, 5.0, 6.0]),
    )
    np.testing.assert_array_equal(markers[0]["pos"], [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(markers[1]["pos"], [4.0, 5.0, 6.0])
    np.testing.assert_allclose(markers[0]["rgba"], np.asarray(TRUE_SOCKET_COLOR) / 255.0)
    np.testing.assert_allclose(markers[1]["rgba"], np.asarray(OBSERVED_SOCKET_COLOR) / 255.0)

def test_shared_metric_schema_matches_cpu_csv_contract():
    row = metric_row("trained", 1, 2, 3.0, {"succeed": True})
    assert list(row) == list(EVAL_METRIC_FIELDS)
    assert row["policy"] == "trained"
    assert row["succeed"] is True
```

- [ ] **Step 2: Run the focused tests and observe the missing module**

Run:

```bash
conda run -n insertjoco-gpu pytest -q \
  scripts/test_single_arm_insert_sb3.py \
  -k 'policy_video_overlay or shared_socket_markers or shared_metric_schema'
```

Expected: collection fails with `ModuleNotFoundError: dexjoco.training.single_arm_insert_visualization`.

- [ ] **Step 3: Move the existing implementation without changing behavior**

Create the module with the existing `PolicyVideoOverlay` implementation and these stable public helpers:

```python
TRUE_SOCKET_COLOR = (35, 235, 85, 255)
OBSERVED_SOCKET_COLOR = (245, 55, 210, 255)
EVAL_METRIC_FIELDS = (
    "policy", "episode", "step", "reward", "succeed", "is_success",
    "keypoint_dist", "tip_to_socket_xy", "tip_to_socket_z",
    "root_to_socket_xy", "root_to_socket_z", "peg_tilt_deg",
    "peg_angvel_norm", "peg_qacc_max", "pinch_to_grasp_dist",
    "finger_peg_max_penetration", "hand_socket_max_penetration",
    "peg_socket_max_penetration", "contact_count", "arm_tau_norm",
    "arm_tau_max_abs", "arm_tau_saturation_frac", "action_norm",
    "action_delta_norm", "step_wall_time", "mujoco_warning",
    "invalid_physics", "invalid_physics_reason", "controller_mode",
    "controller_preset", "safety_profile", "held_peg_mass",
    "held_peg_mass_scale", "gripper_hold_width", "gripper_stiffness",
    "gripper_damping", "gripper_force_limit", "physics_profile",
    "wrist_force_norm", "wrist_torque_norm", "reward_xy", "reward_z",
    "reward_action", "reward_action_gradient", "reward_engage_half",
    "reward_engage", "reward_success", "reward_force_limit",
)

def socket_markers(*, true_position, observed_position):
    size = np.full((3,), 0.0015, dtype=np.float64)
    return (
        {"type": mujoco.mjtGeom.mjGEOM_SPHERE, "size": size,
         "pos": np.asarray(true_position),
         "rgba": np.asarray(TRUE_SOCKET_COLOR, dtype=np.float32) / 255.0},
        {"type": mujoco.mjtGeom.mjGEOM_SPHERE, "size": size,
         "pos": np.asarray(observed_position),
         "rgba": np.asarray(OBSERVED_SOCKET_COLOR, dtype=np.float32) / 255.0},
    )

def write_metrics(output_dir: Path, rows: list[dict[str, Any]]) -> Path:
    path = output_dir / "eval_metrics.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=EVAL_METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path
```

Import and re-export the shared names from `eval_single_arm_insert_sb3.py`; replace `_socket_markers`, `_metric_row`, `_write_metrics`, `_plot_reward_curve`, `_open_writers`, and `_close_writers` with shared calls. Preserve `_extract_policy_wrench` because it unwraps SB3-specific observations.

- [ ] **Step 4: Verify CPU evaluator behavior remains green**

Run:

```bash
conda run -n insertjoco-gpu pytest -q scripts/test_single_arm_insert_sb3.py
conda run -n insertjoco-gpu ruff check \
  dexjoco/dexjoco/training/single_arm_insert_visualization.py \
  scripts/eval_single_arm_insert_sb3.py scripts/test_single_arm_insert_sb3.py
```

Expected: all CPU SB3 tests and Ruff pass.

- [ ] **Step 5: Commit**

```bash
git add dexjoco/dexjoco/training/single_arm_insert_visualization.py \
  scripts/eval_single_arm_insert_sb3.py scripts/test_single_arm_insert_sb3.py
git commit -m '重构(评估): 共享单臂视频可视化契约'
```

### Task 2: Make the video backend and render count explicit in YAML

**Files:**
- Modify: `dexjoco/dexjoco/training/single_arm_insert_config.py:305-320, 688-705`
- Modify: `configs/single_arm_insert/train.yaml:79-92`
- Modify: `scripts/test_single_arm_insert_config.py`
- Modify: `scripts/test_single_arm_insert_gpu_config.py`

- [ ] **Step 1: Add failing configuration tests**

```python
def test_train_video_defaults_resolve_backend_device_and_render_count():
    cpu = compose_single_arm_config("train")
    assert cpu.eval_video.device == "auto"
    assert cpu.eval_video.render_episodes == 1

def test_gpu_video_rejects_explicit_cpu_fallback():
    cfg = compose_single_arm_config("train")
    OmegaConf.set_readonly(cfg, False)
    cfg.simulation.backend = "mjx_warp"
    cfg.eval_video.enabled = True
    cfg.eval_video.device = "cpu"
    with pytest.raises(ValueError, match="GPU eval video cannot use CPU rollout"):
        validate_config("train", cfg)

def test_video_render_episodes_must_fit_evaluation_episodes():
    cfg = compose_single_arm_config("train")
    OmegaConf.set_readonly(cfg, False)
    cfg.eval_video.episodes = 2
    cfg.eval_video.render_episodes = 3
    with pytest.raises(ValueError, match="render_episodes"):
        validate_config("train", cfg)
```

- [ ] **Step 2: Verify the new expectations fail**

Run:

```bash
conda run -n insertjoco-gpu pytest -q \
  scripts/test_single_arm_insert_config.py \
  scripts/test_single_arm_insert_gpu_config.py \
  -k 'video'
```

Expected: missing `render_episodes` and incorrect `device` failures.

- [ ] **Step 3: Implement the structured configuration and validation**

```python
@dataclass
class EvalVideoConfig:
    enabled: bool = False
    every_timesteps: int = 5_000
    max_evaluations: int = 10
    episodes: int = 1
    render_episodes: int = 1
    max_steps: int = 500
    cameras: list[str] = field(default_factory=lambda: ["front", "wrist"])
    seed: int = 100_000
    device: str = "auto"
    compare_random: bool = False
    overlay_enabled: bool = True
    asynchronous: bool = True
    worker_count: int = 1
    drain_on_exit: bool = True
```

Validation must require positive `episodes` and `render_episodes`, enforce `render_episodes <= episodes`, accept only `auto`, `cpu`, or `cuda:0`, and reject `device=cpu` when `simulation.backend=mjx_warp` and video is enabled. Set `train.yaml` to `render_episodes: 1` and `device: auto`.

- [ ] **Step 4: Run config and resolve tests**

```bash
conda run -n insertjoco-gpu pytest -q \
  scripts/test_single_arm_insert_config.py scripts/test_single_arm_insert_gpu_config.py
conda run -n insertjoco-gpu python scripts/train_single_arm_insert.py \
  --cfg job --resolve simulation.backend=mjx_warp eval_video.enabled=true
```

Expected: tests pass; resolved config contains `device: auto` and `render_episodes: 1`.

- [ ] **Step 5: Commit**

```bash
git add configs/single_arm_insert/train.yaml \
  dexjoco/dexjoco/training/single_arm_insert_config.py \
  scripts/test_single_arm_insert_config.py scripts/test_single_arm_insert_gpu_config.py
git commit -m '功能(配置): 定义GPU视频评估语义'
```

### Task 3: Export the exact normalized deterministic actor input

**Files:**
- Modify: `dexjoco/dexjoco/training/policy_export.py:12-77`
- Modify: `scripts/test_single_arm_insert_gpu_eval.py:48-89`

- [ ] **Step 1: Add a failing TorchScript contract test**

```python
def test_exported_actor_returns_exact_normalized_observation(tmp_path):
    policy = _FakeRecurrentPolicy()
    policy.actor_obs_normalizer = nn.Sequential(nn.Identity())
    output = tmp_path / "actor.ts"
    metadata_path = export_recurrent_actor(
        policy, output, checkpoint_path=tmp_path / "model_10.pt"
    )
    module = torch.jit.load(str(output))
    observation = torch.tensor([[1.0, 2.0, 3.0]])
    hidden = torch.zeros(2, 1, 5)
    action, next_hidden, next_cell, normalized = module.forward_with_normalized(
        observation, hidden, hidden
    )
    torch.testing.assert_close(normalized, module.normalizer(observation))
    assert action.shape == (1, 2)
    assert next_hidden.shape == next_cell.shape == (2, 1, 5)
    assert json.loads(metadata_path.read_text())["format"] == (
        "dexjoco_rsl_rl_recurrent_actor_v3"
    )
```

- [ ] **Step 2: Verify failure on the missing exported method**

Run:

```bash
conda run -n insertjoco-gpu pytest -q \
  scripts/test_single_arm_insert_gpu_eval.py::test_exported_actor_returns_exact_normalized_observation
```

Expected: FAIL because `forward_with_normalized` is absent.

- [ ] **Step 3: Implement the version-3 export without breaking `forward`**

```python
@torch.jit.export
def forward_with_normalized(
    self,
    observation: torch.Tensor,
    hidden: torch.Tensor,
    cell: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    normalized = self.normalizer(observation)
    encoded, (next_hidden, next_cell) = self.rnn(
        normalized.unsqueeze(0), (hidden, cell)
    )
    action = self.actor(self.layer_norm(encoded.squeeze(0)))
    return action, next_hidden, next_cell, normalized

def forward(self, observation, hidden, cell):
    action, next_hidden, next_cell, _ = self.forward_with_normalized(
        observation, hidden, cell
    )
    return action, next_hidden, next_cell
```

Change metadata format to `dexjoco_rsl_rl_recurrent_actor_v3`. Keep the original three-value `forward` for deployment and old callers.

- [ ] **Step 4: Run export and RSL-RL tests**

```bash
conda run -n insertjoco-gpu pytest -q \
  scripts/test_single_arm_insert_gpu_eval.py \
  scripts/test_single_arm_insert_rsl_rl_extensions.py
```

Expected: all tests pass, including the existing three-output forward test.

- [ ] **Step 5: Commit**

```bash
git add dexjoco/dexjoco/training/policy_export.py \
  scripts/test_single_arm_insert_gpu_eval.py
git commit -m '功能(评估): 导出策略归一化观测'
```

### Task 4: Build a batched deterministic MJX-Warp video rollout

**Files:**
- Create: `dexjoco/dexjoco/training/gpu_video.py`
- Modify: `dexjoco/dexjoco/sim/mjx/single_arm_insert.py:747-947`
- Create: `scripts/test_single_arm_insert_gpu_video.py`

- [ ] **Step 1: Write failing pure contract tests for seeds, hidden reset, and rows**

```python
from dexjoco.training.gpu_video import (
    GPU_VIDEO_TASK_VERSION,
    initial_recurrent_state,
    select_render_trajectories,
    validate_gpu_video_task,
)

def test_gpu_video_task_requires_mjx_and_versioned_actor():
    task = _gpu_video_task(backend="mujoco_cpu")
    with pytest.raises(ValueError, match="mjx_warp"):
        validate_gpu_video_task(task)
    task = _gpu_video_task(backend="mjx_warp", actor_format="v2")
    with pytest.raises(ValueError, match="actor_v3"):
        validate_gpu_video_task(task)

def test_every_episode_starts_with_zero_recurrent_state():
    hidden, cell = initial_recurrent_state(layers=2, episodes=3, hidden_size=5)
    assert hidden.shape == cell.shape == (2, 3, 5)
    assert torch.count_nonzero(hidden) == torch.count_nonzero(cell) == 0

def test_only_render_episode_prefix_keeps_device_trajectories():
    assert select_render_trajectories(["a", "b", "c"], 1) == ["a"]
```

- [ ] **Step 2: Run tests and observe the missing GPU video module**

```bash
conda run -n insertjoco-gpu pytest -q scripts/test_single_arm_insert_gpu_video.py
```

Expected: collection fails because `gpu_video` does not exist.

- [ ] **Step 3: Implement the task contract and batched rollout**

Define concrete result types and one rollout entry point:

```python
GPU_VIDEO_TASK_VERSION = 2
GPU_ACTOR_FORMAT = "dexjoco_rsl_rl_recurrent_actor_v3"

@dataclass
class CapturedEpisode:
    states: list[Any]
    normalized_wrenches: list[np.ndarray]
    true_socket_positions: list[np.ndarray]
    observed_socket_positions: list[np.ndarray]

@dataclass
class PolicyRollout:
    rows: list[dict[str, Any]]
    episodes: list[CapturedEpisode]
    aggregate: dict[str, float | int]
    timings: dict[str, float]

def initial_recurrent_state(*, layers, episodes, hidden_size, device="cuda:0"):
    hidden = torch.zeros(layers, episodes, hidden_size, device=device)
    return hidden, torch.zeros_like(hidden)
```

`rollout_policy_on_gpu(raw_env, actor, metadata, episodes, render_episodes, max_steps, seed, policy_name)` must:

1. `jax.jit(jax.vmap(raw_env.reset))` all episode seeds in one batch.
2. Use `actor.forward_with_normalized` for trained actions and a seeded uniform JAX action for random.
3. Convert JAX observations and Torch actions with DLPack, never NumPy inside the step loop.
4. Accumulate returns/success/invalid/length only while each episode is active.
5. Capture device states only for the first `render_episodes` entries.
6. Perform one `jax.device_get` after rollout and build CPU `CapturedEpisode` values.

Add `evaluation_diagnostics(state)` to `SingleArmInsertMjxEnv`. It returns arrays for the shared CSV schema, including reward components, socket/tip distances, contact count, penetrations, torque/action norms, wrist force/torque norms, and stable `NaN`/`False` values for CPU-only timing/warning fields. It must not alter training state.

- [ ] **Step 4: Add and run a one-GPU short rollout integration test**

Add a `@pytest.mark.gpu` test using 2 episodes and 4 steps. Assert backend metadata, deterministic repeatability for the same seed, different random actions, two metric records, one captured trajectory, and no CPU `_make_single_env` import.

Run:

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n insertjoco-gpu pytest -q \
  scripts/test_single_arm_insert_gpu_video.py -m gpu
```

Expected: PASS after one JIT compile; result reports `backend == "mjx_warp"`.

- [ ] **Step 5: Commit**

```bash
git add dexjoco/dexjoco/training/gpu_video.py \
  dexjoco/dexjoco/sim/mjx/single_arm_insert.py \
  scripts/test_single_arm_insert_gpu_video.py
git commit -m '功能(评估): 添加GPU批量确定性视频回放'
```

### Task 5: Stream GPU states through the CPU renderer with full overlays

**Files:**
- Modify: `dexjoco/dexjoco/training/gpu_video.py`
- Modify: `dexjoco/dexjoco/training/single_arm_insert_visualization.py`
- Modify: `scripts/test_single_arm_insert_gpu_video.py`

- [ ] **Step 1: Add failing scene and artifact tests**

```python
def test_mjv_scene_marker_adapter_adds_true_and_observed_spheres():
    scene = _empty_scene_with_capacity(2)
    add_socket_markers_to_scene(
        scene, true_position=np.array([0.1, 0.2, 0.3]),
        observed_position=np.array([0.4, 0.5, 0.6]),
    )
    assert scene.ngeom == 2
    np.testing.assert_allclose(scene.geoms[0].pos, [0.1, 0.2, 0.3])
    np.testing.assert_allclose(scene.geoms[1].pos, [0.4, 0.5, 0.6])

def test_gpu_artifact_names_match_cpu_and_never_combine_policies(tmp_path):
    result = render_gpu_video_artifacts(
        _fake_rollouts(), _tiny_mj_model(), tmp_path,
        cameras=("front", "wrist"), overlay_enabled=True,
    )
    assert {Path(path).name for path in result["videos"]} == {
        "trained_front.mp4", "trained_wrist.mp4",
        "random_front.mp4", "random_wrist.mp4",
    }
    assert not list(tmp_path.glob("trained_vs_random_*.mp4"))
    assert (tmp_path / "eval_metrics.csv").is_file()
    assert (tmp_path / "reward_curve.png").is_file()
```

- [ ] **Step 2: Verify failures on absent renderer functions**

```bash
conda run -n insertjoco-gpu pytest -q scripts/test_single_arm_insert_gpu_video.py \
  -k 'scene_marker or artifact_names'
```

Expected: missing `add_socket_markers_to_scene` and `render_gpu_video_artifacts`.

- [ ] **Step 3: Implement streaming state replay and atomic MP4 output**

Add a shared `add_socket_markers_to_scene` that calls `mujoco.mjv_initGeom` twice using the same `socket_markers` descriptions. Implement rendering as:

```python
def render_episode(model, episode, writer, camera, overlay):
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(
        model,
        height=int(model.vis.global_.offheight),
        width=int(model.vis.global_.offwidth),
    )
    try:
        overlay.reset()
        for state, wrench, true_pos, observed_pos in zip(
            episode.states, episode.normalized_wrenches,
            episode.true_socket_positions, episode.observed_socket_positions,
        ):
            data.qpos[:] = state.data.qpos
            data.qvel[:] = state.data.qvel
            data.mocap_pos[:] = state.data.mocap_pos
            data.mocap_quat[:] = state.data.mocap_quat
            data.xfrc_applied[:] = state.data.xfrc_applied
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera)
            add_socket_markers_to_scene(
                renderer.scene, true_position=true_pos,
                observed_position=observed_pos,
            )
            overlay.append_wrench(wrench)
            writer.append_data(overlay.apply(renderer.render()))
    finally:
        renderer.close()
```

Write to `<name>.tmp.mp4`, close successfully, then `os.replace` it to `<name>.mp4`. Generate shared CSV and reward curve after rollout. Return separate timing fields for rollout, device transfer, render, and encode.

- [ ] **Step 4: Run artifact tests plus a real short render smoke**

```bash
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 conda run -n insertjoco-gpu pytest -q \
  scripts/test_single_arm_insert_gpu_video.py
```

Expected: decodeable trained/random front/wrist MP4s; marker and overlay pixel assertions pass.

- [ ] **Step 5: Commit**

```bash
git add dexjoco/dexjoco/training/gpu_video.py \
  dexjoco/dexjoco/training/single_arm_insert_visualization.py \
  scripts/test_single_arm_insert_gpu_video.py
git commit -m '功能(评估): 回放GPU状态并恢复完整可视化'
```

### Task 6: Replace the CPU sidecar with a versioned, progressive GPU queue

**Files:**
- Modify: `dexjoco/dexjoco/training/async_video.py`
- Modify: `dexjoco/dexjoco/training/rsl_rl_extensions.py:312-352`
- Modify: `scripts/test_single_arm_insert_gpu_services.py:45-180`
- Modify: `scripts/test_single_arm_insert_rsl_rl_extensions.py`

- [ ] **Step 1: Write failing queue state, provenance, WandB, and cancellation tests**

```python
def test_video_queue_submits_only_one_pending_task(tmp_path, monkeypatch):
    manager = _manager_with_controlled_executor(tmp_path, monkeypatch)
    manager.schedule(global_steps=30, actor_path="actor.ts",
                     metadata_path="actor.metadata.json", params_path="params.yaml")
    assert [task["status"] for task in manager.tasks] == [
        "running", "pending", "pending"
    ]
    manager.poll()
    assert [task["status"] for task in manager.tasks] == [
        "completed", "running", "pending"
    ]

def test_gpu_task_records_backend_and_render_count(tmp_path, monkeypatch):
    manager = _manager_with_controlled_executor(tmp_path, monkeypatch)
    manager.schedule(global_steps=10, actor_path="actor.ts",
                     metadata_path="actor.metadata.json", params_path="params.yaml")
    task = manager.tasks[0]
    assert task["task_version"] == 2
    assert task["backend"] == "mjx_warp"
    assert task["render_episodes"] == 1

def test_cancel_marks_pending_and_stops_executor(tmp_path, monkeypatch):
    manager = _manager_with_controlled_executor(tmp_path, monkeypatch)
    manager.schedule(global_steps=20, actor_path="actor.ts",
                     metadata_path="actor.metadata.json", params_path="params.yaml")
    manager.cancel()
    assert {task["status"] for task in manager.tasks} <= {"cancelled", "completed"}
    assert manager.executor.stopped is True
```

- [ ] **Step 2: Run focused queue tests and observe current all-running behavior**

```bash
conda run -n insertjoco-gpu pytest -q \
  scripts/test_single_arm_insert_gpu_services.py \
  scripts/test_single_arm_insert_rsl_rl_extensions.py -k 'video'
```

Expected: task provenance missing, all futures submitted, and cancellation API absent.

- [ ] **Step 3: Implement one-at-a-time scheduling and GPU dispatch**

Delete `render_exported_actor_task`'s CPU environment logic. Import `render_gpu_video_task` lazily inside the worker. `_submit_next_pending` must submit only the first pending task when no future is active:

```python
def _submit_next_pending(self) -> None:
    if self.executor is None or self.futures:
        return
    for index, task in enumerate(self.tasks):
        if task["status"] != "pending":
            continue
        task["status"] = "running"
        self.futures[index] = self.executor.submit(render_gpu_video_task, task)
        print(f"[eval-video] start step={task['global_environment_steps']}", flush=True)
        self._persist()
        return
```

`poll` marks one task completed, logs all returned MP4s and aggregate metrics to WandB, prints timing/progress, removes the future, then calls `_submit_next_pending`. `drain` waits for the active future only and repeatedly polls. `cancel` marks pending/running tasks cancelled, calls `shutdown(wait=False, cancel_futures=True)`, and persists.

Every task includes `task_version`, `backend`, `actor_format`, `episodes`, `render_episodes`, camera and overlay configuration. Resume converts only version-2 running tasks to pending; legacy tasks become failed with an explicit incompatibility message.

- [ ] **Step 4: Run services, resume, and WandB tests**

```bash
conda run -n insertjoco-gpu pytest -q \
  scripts/test_single_arm_insert_gpu_services.py \
  scripts/test_single_arm_insert_rsl_rl_extensions.py \
  scripts/test_single_arm_insert_gpu_release.py
```

Expected: queue tests pass and checkpoint state still restores before worker start.

- [ ] **Step 5: Commit**

```bash
git add dexjoco/dexjoco/training/async_video.py \
  dexjoco/dexjoco/training/rsl_rl_extensions.py \
  scripts/test_single_arm_insert_gpu_services.py \
  scripts/test_single_arm_insert_rsl_rl_extensions.py
git commit -m '修复(训练): 使用渐进式GPU视频队列'
```

### Task 7: Make interruption terminate the entire distributed/video tree

**Files:**
- Modify: `scripts/train_single_arm_insert.py:27-46`
- Modify: `scripts/train_single_arm_insert_rsl_rl.py:160-235`
- Modify: `scripts/train_single_arm_insert_gpu.sh`
- Modify: `scripts/test_single_arm_insert_gpu_script.py`
- Modify: `scripts/test_single_arm_insert_gpu_services.py`

- [ ] **Step 1: Add failing process-tree and interrupt-path tests**

```python
def test_gpu_launcher_terminates_child_tree_on_sigterm(tmp_path):
    completed = _run_interruptible_wrapper(tmp_path)
    assert completed.returncode in {128 + signal.SIGINT, -signal.SIGINT}
    assert not _recorded_descendant_pids(tmp_path)

def test_interrupted_training_cancels_video_instead_of_draining(monkeypatch):
    video = _RecordingVideoManager()
    runner = _InterruptingRunner()
    with pytest.raises(KeyboardInterrupt):
        _run_training_body(runner=runner, video_manager=video)
    assert video.cancelled is True
    assert video.drained is False
```

- [ ] **Step 2: Verify Ctrl-C semantics fail under the current `subprocess.run` path**

```bash
conda run -n insertjoco-gpu pytest -q \
  scripts/test_single_arm_insert_gpu_script.py \
  scripts/test_single_arm_insert_gpu_services.py -k 'interrupt or terminate'
```

Expected: descendant process remains alive or the video manager drains on interruption.

- [ ] **Step 3: Implement explicit process-tree termination and cancel path**

Replace `subprocess.run` with `Popen`; discover descendants recursively from `/proc/<pid>/task/<pid>/children`, send SIGTERM deepest-first, wait up to five seconds, then SIGKILL survivors:

```python
process = subprocess.Popen(spec.command, cwd=ROOT, env=environment)
try:
    return_code = process.wait()
except KeyboardInterrupt:
    terminate_process_tree(process.pid, grace_seconds=5.0)
    raise
if return_code:
    raise subprocess.CalledProcessError(return_code, spec.command)
```

In `train_single_arm_insert_rsl_rl.py`, track `interrupted = False`; on `KeyboardInterrupt`, set it true and re-raise. In `finally`, call `video_manager.cancel()` when interrupted, otherwise honor `drain_on_exit`; always finish WandB and destroy the process group.

Add a shell trap that forwards INT/TERM to the Python launcher PID when the wrapper is backgrounded for signal control, waits for it, and returns the signal-compatible status.

- [ ] **Step 4: Run signal tests and a manual short torchrun interruption smoke**

```bash
conda run -n insertjoco-gpu pytest -q \
  scripts/test_single_arm_insert_gpu_script.py \
  scripts/test_single_arm_insert_gpu_services.py

CUDA_VISIBLE_DEVICES=0 NUM_DEVICES=1 NUM_ENVS_PER_DEVICE=32 \
  timeout --signal=INT --kill-after=10s 30s \
  bash scripts/train_single_arm_insert_gpu.sh \
  training.total_timesteps=100000000 eval_video.enabled=false

pgrep -af '[t]rain_single_arm_insert|[t]orch.distributed|[f]fmpeg' && exit 1 || true
```

Expected: pytest passes; timeout-triggered run exits without residual ranks or ffmpeg.

- [ ] **Step 5: Commit**

```bash
git add scripts/train_single_arm_insert.py scripts/train_single_arm_insert_rsl_rl.py \
  scripts/train_single_arm_insert_gpu.sh scripts/test_single_arm_insert_gpu_script.py \
  scripts/test_single_arm_insert_gpu_services.py
git commit -m '修复(训练): 中断时清理GPU训练进程树'
```

### Task 8: End-to-end GPU video evidence, documentation, and release verification

**Files:**
- Modify: `scripts/eval_single_arm_insert_rsl_rl.py`
- Modify: `scripts/test_single_arm_insert_gpu_eval.py`
- Modify: `docs/single_arm_insert_gpu_training.md:64-116, 140-146`
- Modify: `docs/single_arm_insert_hydra_wandb.md:51-58`
- Modify: `CHANGELOG.md`

- [ ] **Step 1: Add a canonical evaluator parity test**

Refactor the canonical GPU evaluator to call the same rollout primitive and test identical records:

```python
def test_periodic_video_and_canonical_gpu_eval_share_records(gpu_checkpoint, tmp_path):
    canonical = evaluate_gpu_records(
        checkpoint=gpu_checkpoint, episodes=2, max_steps=8, seed=321
    )
    periodic = render_gpu_video_task(
        _task_for(gpu_checkpoint, tmp_path, episodes=2,
                  render_episodes=1, max_steps=8, seed=321)
    )
    assert periodic["records"]["trained"] == canonical
    assert periodic["backend"] == "mjx_warp"
```

- [ ] **Step 2: Run the parity test and verify duplicate evaluator logic fails**

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n insertjoco-gpu pytest -q \
  scripts/test_single_arm_insert_gpu_eval.py \
  scripts/test_single_arm_insert_gpu_video.py -m gpu
```

Expected before refactor: records are produced by different paths or the shared callable is absent.

- [ ] **Step 3: Reuse the rollout primitive and update documentation**

Make `eval_single_arm_insert_rsl_rl.py` call `rollout_policy_on_gpu` for trained records and optional captured states. Document:

- physics/reward/success are MJX-Warp; only rasterization/encoding are CPU;
- exact trained/random file names;
- anchors and normalized six-axis force overlay;
- `episodes` versus `render_episodes`;
- queue progress, normal drain, and interrupt cancellation;
- practical launch example with `eval_video.max_evaluations=3` and `render_episodes=1`.

Replace CHANGELOG claims about a CPU video sidecar and combined trained-vs-random files with the verified GPU rollout/state replay contract.

- [ ] **Step 4: Run full verification**

```bash
conda run -n insertjoco-gpu pytest -q scripts/test_single_arm_insert_*.py
conda run -n insertjoco-gpu ruff check dexjoco/dexjoco scripts
git diff --check
bash -n scripts/train_single_arm_insert_gpu.sh
```

Then run one real artifact smoke from a valid checkpoint:

```bash
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n insertjoco-gpu \
  python scripts/eval_single_arm_insert_rsl_rl.py \
  simulation.backend=mjx_warp \
  gpu_eval.run_dir=logs/single_arm_insert_sb3/4mm_std_step_noise_20260714_210430 \
  gpu_eval.episodes=2 gpu_eval.num_envs=2 gpu_eval.max_steps=16 \
  gpu_eval.render_episodes=1 gpu_eval.cpu_verification.enabled=false
```

Expected evidence:

- full tests, Ruff, diff check, and shell syntax pass;
- metrics identify `mjx_warp`;
- trained front/wrist MP4s decode;
- optional random files are separate;
- sampled frames contain both socket anchors and the six-axis panel;
- timing JSON separates rollout, transfer, rendering, and encoding;
- no residual evaluator or ffmpeg processes.

- [ ] **Step 5: Commit**

```bash
git add scripts/eval_single_arm_insert_rsl_rl.py \
  scripts/test_single_arm_insert_gpu_eval.py \
  docs/single_arm_insert_gpu_training.md docs/single_arm_insert_hydra_wandb.md \
  CHANGELOG.md
git commit -m '文档(评估): 记录GPU视频完整兼容验证'
```

## Final review checklist

- [ ] Every production change was preceded by a focused failing test and observed expected failure.
- [ ] CPU SB3 output behavior still passes its original tests after helper extraction.
- [ ] GPU periodic video contains no call or fallback to `_make_single_env`.
- [ ] Deterministic actions and zero recurrent state per episode are tested.
- [ ] GPU video records equal canonical GPU evaluator records for identical checkpoint/seeds.
- [ ] File names, CSV columns, reward plot, marker colors, force overlay, cameras, FPS, and WandB keys match CPU.
- [ ] Quantitative episodes and rendered episodes are separately configurable in `train.yaml`.
- [ ] Queue progress and cancellation are covered; interruption leaves no process or ffmpeg child.
- [ ] Full regression, Ruff, `git diff --check`, shell syntax, and real single-GPU artifact smoke pass.
