# xArm 7 sim-to-real deployment

This deployment belongs to InsertJoco. TacInsert and the laboratory
`xarm-sdk` checkout are references only; none of their policy runners are used
by this path.

## Policy contract

The exported `model_120.pt` actor consumes 25 raw values in this order:

1. policy fingertip position relative to the socket entry centre (3);
2. absolute fingertip quaternion in canonical WXYZ order (4);
3. fingertip linear and angular velocities in the robot base frame (3 + 3);
4. tared and EMA-filtered wrist force/torque (6);
5. the previous filtered action (6).

The actor is a two-layer 1024-unit LSTM followed by LayerNorm and an
ELU MLP. The TorchScript artifact includes observation normalization from the
checkpoint. The policy runs at 50 Hz. Raw actions are clipped to `[-1, 1]`,
filtered with alpha `0.07`, and mapped to XYZ/yaw using
`[10, 10, 7] mm` and `0.035 rad`. The real runtime additionally limits every
command to `[0.5, 0.5, 0.35] mm` and `0.0035 rad`.

## Artifact provenance

- Source checkpoint iteration: 120.
- Source checkpoint SHA256:
  `f3f23fd4ffcf5ff2d2a7b886116bda7241b90f7fccd2152af06c8a81af276437`.
- TorchScript SHA256:
  `e3c3f952dc8a84de673cb08ed8d70869eb29b78ab963c685a6cda12964379abe`.
- RSL-RL/TorchScript 32-step maximum absolute error: `0.0`.
- NumPy fallback/RSL-RL 32-step maximum absolute error:
  `4.76837158203125e-07`.

Artifacts live in the ignored `sim2real/artifacts/` directory and must never be
committed.

## Laboratory runtime

The deployment copy is `/home/haoce/insertjoco`. Use the existing
`/home/haoce/miniconda3/envs/xarm_dp` environment, which provides Python 3.10,
Torch 2.12.1, NumPy 2.2.6, and xArm SDK 1.18.4. PyYAML 6.0.3 was copied from the
same machine's `xarm-mimic` Python 3.10 environment because the laboratory DNS
cannot resolve the Volcengine mirror. Torch runs on CPU with four intra-op
threads. Measured policy inference is about 5.7 ms per step.

Read-only hardware preflight:

```bash
cd /home/haoce/insertjoco
/home/haoce/miniconda3/envs/xarm_dp/bin/python \
  -m script.sim2real.run_xarm_policy \
  --config sim2real/configs/xarm7_lab_model120.yaml \
  --mode read-only --samples 20 \
  --output logs/sim2real/read_only.jsonl
```

Shadow inference uses `--mode shadow --duration-s 10`. It never prepares
motion. Execute mode additionally requires all three of `--enable-motion`, the
exact config SHA256, and
`--acknowledge-policy-contact INSERTJOCO_CONTACT`. The runtime then uses xArm
mode 1 with `set_servo_cartesian`, stops on loop deadline or force/torque limit,
and requests controller state 4 on exit.

## Laboratory HOME motion

Do not call the controller factory `move_gohome` on this installation. Its
controller-zero path is not environment-aware and contacted the table on
2026-07-28, producing controller collision code C31. The
`script.sim2real.home_xarm` entry point is therefore diagnostic-only and
rejects `--execute` before making any robot mutation.

The laboratory custom HOME joint values also have no reliable commissioning
provenance: the current YAML values were last overwritten by an uncommitted
`save_current_home.sh` run on 2026-07-16. Treat them only as a source for the
known Cartesian workspace point, not as a collision-free joint trajectory.

The verified Cartesian workspace pose is `[511.278, -0.109, 244.540] mm` with
RPY `[-180, 0, 0] deg` (tool pointing down). It was reached without error by
four separately checked low-speed segments: vertical retreat to `Z=300 mm`,
orientation at that height, XY translation at that height, and final vertical
descent. This observation is not a general-purpose motion primitive: re-check
the current scene and clearance before every reuse.

## Commissioning gates

The checked-in laboratory profile is intentionally not motion-ready until
these three facts are physically recorded:

- `policy_from_api`: transform from the configured xArm API/TCP frame to the
  simulated `panda_fingertip_centered` policy frame. The configured 237 mm TCP
  offset must not be added a second time.
- `socket.position_base_m`: centre of the selected circular socket at its entry
  plane, not the socket body origin or bottom.
- six-axis wrench frame/sign mapping from the compensated xArm reading into the
  simulated wrist-site frame.

The initial fingertip down-axis must also be within 0.035 rad (2.0 degrees) of
base `-Z`. The first laboratory shadow attempt correctly stopped before policy
inference because the current pose was tilted 6.494 degrees. This is a setup
condition, not a policy failure.

The trained default physical geometry is the legacy round asset scaled by 1.5:
an 11.9 mm diameter insertion shaft, a policy grasp centre 60 mm above its
insertion tip, and a socket-entry observation frame. The physical peg and the
chosen circular hole must match that geometry before contact trials.

## Cameras

`python -m script.sim2real.capture_realsense --output-dir ...` captures aligned
RGB-D from the three known devices: robot-left D435i `242222070248`,
robot-right D435 `138422075015`, and wrist D405 `352122274606`. Camera files go
under ignored run logs.
