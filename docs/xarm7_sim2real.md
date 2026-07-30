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
command to `[0.35, 0.25, 0.5] mm` and `0.0035 rad`. These values were
commissioned against a successful model-120 MJLab trace: actual 20 ms motion
was about 0.35/0.23 mm p95 for X/Y and 0.50 mm mean for Z. They match realized
simulated closed-loop motion rather than the 10/10/7 mm controller targets.

## Directional contact recovery

The real deployment no longer treats every contact-force limit as an immediate
episode stop. `sim2real.contact.ContactRecoverySupervisor` implements a
unilateral insertion-axis constraint:

- below the contact threshold, the actor controls XYZ/yaw normally;
- once compressive insertion-axis force crosses the soft threshold, further
  inward translation is removed while tangential XY/yaw commands remain;
- while force remains above the unload target, the supervisor commands a
  bounded outward step instead of merely holding the loaded position;
- hysteresis, minimum recovery time, and a maximum recovery duration prevent
  threshold chatter and unbounded sliding;
- processed total force/torque, raw force/torque, and lateral force retain
  independent emergency-stop paths.

The actor still observes its filtered policy action rather than the guarded
physical displacement. This matches the simulator contract, where a requested
inward target can remain active while contact prevents the realized inward
motion. The guarded target and complete recovery decision are logged on every
step for later comparison.

The checked-in thresholds are replay-only provisional values. The profile has
`contact_recovery.verified: false`, so execute mode fails closed until the
complete G2/F-T/peg tool chain has been recommissioned. Shadow inference and
offline replay remain available.

Offline replay never connects to the robot:

```bash
python -m script.sim2real.replay_contact_recovery \
  --config sim2real/configs/xarm7_lab_model120.yaml \
  --input logs/sim2real/execute_contact.jsonl \
  --output logs/sim2real/execute_contact_replayed.jsonl
```

## Selected controller backend

The laboratory profile intentionally disables the xArm native F/T admittance
application. Execute mode uses the previously commissioned mode-1 Cartesian
servo path. The directional contact supervisor is the only soft-contact layer:

- free inward motion is limited to 0.1 mm per 20 ms tick, while XY/yaw retain
  their existing hardware caps;
- axial force at or above 6 N enters recovery even if the current policy tick
  requests only XY/yaw correction;
- recovery removes every inward Z component and preserves XY/yaw;
- above 4 N it commands a bounded 0.5 mm outward Z step per 20 ms tick;
- insertion can resume only after force is at or below 2 N for five confirmed
  ticks and the 15-tick minimum recovery interval has elapsed;
- recovery exceeding 100 ticks, lateral force above 12 N, total processed force
  above 20 N, or the existing raw limits still causes a hard stop.

The optional native-admittance implementation remains in the repository for
future experiments, but the checked-in profile has
`native_admittance.enabled: false`. This path therefore does not select an F/T
application mode or configure M/K/B parameters during motion preparation.
The dedicated commissioning entry point follows UFACTORY's official sequence
in controller mode 0, remains silent for the firmware's two-second asynchronous
transition, and then verifies F/T application mode 1 and bounded drift. It does
not send a policy, position, or mode-1 Cartesian-servo command.

The no-contact laboratory acceptance on 2026-07-30 used the `base-z`
candidate and confirmed controller mode 0/state 2, F/T application mode 1,
an empty command buffer, zero motion commands, and zero measured TCP drift.
Cleanup then returned the controller to state 4 with F/T application mode 0
and sampling disabled. The production profile intentionally remains disabled
until the later compliance-direction, parameter, and contact gates are
commissioned independently.

A second no-contact acceptance found that the first position command is
rejected with controller code 9 while the application remains in sleeping
state 2. Requesting state 0 only after the two-second silent transition keeps
F/T mode 1 active and makes mode-0 `set_position(wait=False)` available. A
base +Z 1 mm command at 2 mm/s completed in 0.71 s and returned in 0.81 s;
round-trip error was 0.094 mm, maximum force was 3.40 N, and transverse and
orientation drift were negligible. This verifies only the no-contact command
path; the checked-in profile remains disabled until the other gates pass.

The policy-rate follow-up did not pass. A two-second 50 Hz stream used a smooth
base-Z target that stayed between the starting pose and +0.5 mm. Python/SDK
dispatch achieved 50.00 Hz with 1.31 ms p95 call latency, but the mode-0 motion
planner began accumulating commands: the reported queue reached one at command
46 and two at command 48. The safety gate stopped the stream at 0.94 s. At that
point the target was +0.496 mm while the reported motion was only +0.145 mm, a
0.350 mm tracking deficit. Force remained below 3.38 N and cleanup returned the
controller to state 4 with F/T mode 0. The checked-in
`command_mode_verified` gate is therefore false: low-rate motion works, but raw
50 Hz `set_position(wait=False)` is not a valid InsertJoco execution backend.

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
