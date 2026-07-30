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
`[10, 10, 7] mm` and `0.035 rad`. The real runtime preserves those trained
target scales. Mode 7 replanning plus the configured 20 mm/s and 100 mm/s^2
limits bound realized motion; clipping the targets themselves to sub-mm values
was removed because it changed the LSTM's action/observation distribution.
Synthetic socket-position noise is also disabled on the real robot.

Yaw remains limited to 0.035 rad per command. Each absolute yaw target is
anchored to the measured robot yaw, not the previous unachieved target. A
two-second trial showed why this is necessary: accumulated targets reached
-128.4 degrees while the robot had reached only -7.1 degrees, which made the
Cartesian planner synchronize a 7 mm translation with an enormous rotation
and almost stopped the insertion motion.

## Selected controller backend

The laboratory profile selects native F/T admittance application mode 1 with
base-Z compliance, then switches the controller once to Mode 7 for online
Cartesian replanning. Firmware v2.7.1 requires this exact handshake:

1. enter the official controller-mode-0 admittance sequence and remain silent
   for two seconds;
2. call `set_mode(7)` once and allow state 5 `MODE_CHANGE` to settle;
3. call `set_state(0)` once and immediately send the first current-pose target.

Reissuing Mode 7 creates a second state 5 and clears commands. Waiting or
querying between the final `set_state(0)` and the first target can instead make
that first target fail with controller code 9.

The Mode-7 acceptance sent 100 targets in two seconds at 49.9985 Hz with queue
count zero. A 0.5 mm base-Z `sin^2` trajectory reached 0.4576 mm with about
200 ms lag and 0.0459 mm aligned RMSE. The production policy path subsequently
sent 100/100 targets at 49.947 Hz with queue count zero.

The contact-stage run also established two limits that must not be hidden:

- native admittance does not by itself cap a continuing position target; after
  yaw anchoring restored normal translation, the robot moved about 34.6 mm in
  two seconds and reached 20.02 N at the physical insertion bottom;
- the EMA-processed wrench was still only 0.14 N on the last logged policy
  sample, so production now has a separate 8 N / 0.2 Nm stop on the fresh
  compensated wrench, before the 35 N / 4 Nm absolute hard limit.

`commission_xarm_policy_contact.py` keeps the controller armed after a staged
policy run, immediately replaces the last target with a hold, retreats 5 mm in
base +Z at 50 Hz, and only then disables admittance. A loaded start is allowed
to unload, but force may not rise by more than 2 N and may never reach the raw
hard limit. The first physical run required the independently proven mode-0,
0.5 mm-step emergency retreat because the initial version rejected the already
loaded 20 N sample before sending +Z; after 5 mm, fresh sampling returned to the
normal approximately 2.9 N gravity baseline.

The staged run left the round peg visibly inserted and unloaded. Nevertheless,
the checked-in profile intentionally keeps `compliant_axis_verified: false`
and `parameters_verified: false`: the observed 20 N bottoming event disproves
the stronger claim that the present M/K/B values alone make unrestricted
contact execution safe. Standard execute therefore remains fail-closed while
the commissioning wrapper is the only permitted contact path.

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
and requests controller state 4 on exit. Every log row records the selected
controller backend, raw policy target, guarded target, and contact-recovery
decision.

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

The laboratory profile was commissioned on 2026-07-28:

- The configured xArm API/TCP is the physical gripper-end pinch point and is
  used as the simulated `panda_fingertip_centered` frame. The controller's
  configured 237 mm offset is already included and is not added again.
- The white peg was manually taught with its tip flush to the selected black
  circular socket. Taught TCP was `[510.334, 9.861, 85.681] mm`, with RPY
  `[-179.800, 2.678, 0.259] deg` and no contact load.
- The peg protrusion was measured with a ruler as 50--60 mm. Using the 55 mm
  midpoint gives physical entry `[507.764, 10.041, 30.741] mm`; the uncertainty
  contributes only about +/-0.24 mm laterally at the taught tilt.
- The checked-in socket position `[507.764, 10.041, 25.741] mm` is the policy
  observation proxy, not the literal top surface. Its 5 mm axial compensation
  preserves the trained 60 mm pinch-to-tip relationship. At the commissioned
  initial TCP `[507.764, 10.041, 106.741] mm`, the actor sees 81 mm while the
  real peg tip is about 21 mm above the physical entry.
- The six-direction paired xArm F/T sign calibration from the same physical
  tool chain and down-facing pose is reused. The MuJoCo attachment/pinch axes
  and configured xArm TCP axes use the identity mapping. Runtime per-episode
  tare remains enabled.

This sign check is not a force-control-grade system calibration. Before
verifying the directional recovery thresholds, commission all of the following:

- controller-side load and centre-of-mass compensation for the complete
  F/T/G2/peg tool chain;
- controller zero/offset health after the previous sensor overload;
- signed insertion-axis force and force magnitude against a known reference;
- sensor/TCP/policy wrench-frame rotation and, if their origins differ, the
  torque shift caused by the sensor-to-TCP lever arm;
- no-contact per-episode tare at the fixed downward start pose.

The checked-in profile keeps `contact_recovery.verified: false`, so execute mode
remains fail-closed until the 6/4/2 N thresholds and positive-Z unload direction
are confirmed online. Native-admittance commissioning is outside the selected
path. Software tare affects the actor observation only and cannot replace the
sensor and tool-chain checks above.

The initial fingertip down-axis must also be within 0.035 rad (2.0 degrees) of
base `-Z`. The first laboratory shadow attempt correctly stopped before policy
inference because the current pose was tilted 6.494 degrees. This is a setup
condition, not a policy failure.

The trained default physical geometry is the legacy round asset scaled by 1.5:
an 11.9 mm diameter insertion shaft, a policy grasp centre 60 mm above its
insertion tip, and a socket-entry observation frame. The physical peg and the
chosen circular hole must match that geometry before contact trials.

During manual teaching the user briefly overloaded the F/T sensor, producing
controller error 53. The controller disabled F/T sampling and held the last
sample. Sampling was explicitly re-enabled without changing zero or load
parameters; the recovered no-contact baseline was about 3.5 N and 0.055 Nm.
The overload pose was discarded. The final flush pose above is a later clean
sample with about 3.35 N and 0.052 Nm.

`script.sim2real.teach_xarm` provides a serial-checked joint-teaching session,
continuous health logging, signal-aware shutdown, and return to state 4/mode 0.
On this controller, state 5 is an observed stopped/not-ready state after manual
stop or teaching exit; it is accepted only when error/warning, command queue,
and moving checks are all clean, after which the normal enable/mode-2/state-0
sequence must still succeed.

## Cameras

`python -m script.sim2real.capture_realsense --output-dir ...` captures aligned
RGB-D from the three known devices: robot-left D435i `242222070248`,
robot-right D435 `138422075015`, and wrist D405 `352122274606`. Camera files go
under ignored run logs.
